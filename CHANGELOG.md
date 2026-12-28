# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

Standard mode puts fewer numbers of a table into the wrong row or under the wrong
column name, and names the tables to check first.

**When you upgrade**

- bibr downloads a new table model (124 MB) when it first reads a PDF with a table.
  The old one is no longer used.
- A computer without internet access needs this model first. Read a PDF with a table
  while it is online, or copy the model there. Without it, bibr only warns and rebuilds
  tables from the positions of the words alone, which is much worse.
- Papers in the OCR cache are read again once.
- With one of bibr's own language models, `--xl` and `--llm` also need the model that
  Standard mode reads title pages with (0.3 GB). bibr downloads it if it is not there yet.
- If `OCR_TABLE_SPECIALIST_MODEL_ID` points to a copy of the old model, remove the
  setting. bibr cannot use that model any more: it logs a warning and rebuilds tables
  from the positions of the words alone.
- If `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GOOGLE_GEMINI_BASE_URL` or
  `GROQ_BASE_URL` in your environment names a public host with plain `http://`, bibr no
  longer sends your key there. Use `https://`, or set `LLM_ALLOW_INSECURE_HTTP=true`.

### Added

- Standard mode names the tables whose numbers may stand in the wrong row or column.
  The new warning `VAL_TABLE_SUSPECT` in `extraction.validation.issues` gives their
  numbers and pages, and `evidence_ids` their `table_id` (`table:2`). `bibr chew`,
  `bibr inspect` and the demo show it. It never holds back a result. In our tests it
  named 15% of the tables. Nearly half of these had a mistake, and one in ten of the
  others.
- Standard mode gives authors their roles. It reads the author-contributions statement,
  as a list ("Conceptualization: A.P., B.L.") or as sentences ("A.P. designed the
  study"), and fills `role` and `credit_roles`, which only XL mode did. No language
  model is involved. In 200 new papers it found 97% of the roles in the publisher's XML,
  and 98% of the roles it gave were right.
- XL mode reads the roles with the same rules, which find more of them than its language
  model and get fewer wrong. It asks the model only where the rules read nothing.
  `CONTRIBUTION_RULES=false` asks the model for every paper, as before.
- `evaluation.jats_metrics` scores p-values, test statistics, tables, headings,
  paragraphs, statements and grant numbers against the publisher's XML. New
  measures: numbers in the right row and column of a table, with and without the
  right row label and column name, and p-values with a power of ten that a
  program can read.
- `evaluation.paper_shares` gives the share of papers without any mistake for
  each measure, and the shares with something missing, something false, or both.
- `evaluation.evaluate` accepts each printed version of a title or a name when the
  gold lists several (`title_alternatives`, `name_alternatives`).

### Changed

- With one of bibr's own language models, which `--llm local` loads unless you name
  another, `--xl` and `--llm` read title, authors, abstract and keywords the way Standard
  mode does. They ask the language model only where that reading is unsure, or leaves out a
  name the byline prints. In our 420 test papers the abstracts were better, the author
  lists at least as good, and a run took about 20% less time. With any other model nothing
  changes. `ML_FRONT_TAGGER_MODE=off` asks the language model for everything, as before.
- Standard mode finds the rows and columns of tables with another model,
  [AE3-TL](https://huggingface.co/APEXE3HQ/ae3-tl) by APEX:E3. bibr loads it from
  [our unchanged copy](https://huggingface.co/scienceverse/bibr-ae3-tl). It looks at the
  whole page, the old one only at the cut-out table. All words and numbers still come
  from the PDF.
  In the [300 new papers](LIMITATIONS.md#on-300-new-papers), 13% of the tables now have
  a number in the wrong row, or a wrong row or column name; in 0.10.0 it was 26%. We
  also used these papers to improve the reading. In 300 other papers, the share fell
  from 24% to 14%.
- bibr corrects the model where the printed words show more than it found. It adds
  missed rows and columns, divides rows that share a box, and counts all lines of a
  header as header rows. In a list of abbreviations, each entry is a row. Raised and
  lowered marks stay with the word they belong to.
- A name in the first column that stands for several rows is more often one merged
  cell. `contents` repeats it in each of these rows, where it often left the later
  rows empty.
- A note below the last row that belongs to the table's area gets a row of its own.
  Before, its words ran into the cells above.
- bibr warns about authors and abstracts only where it has found something wrong.
  `VAL_AUTHOR_MISSING` gives the names in the byline that the list of authors lacks,
  `VAL_AUTHOR_UNGROUNDED` the authors that the paper does not print, or that stand in
  another place of the byline. `VAL_ABSTRACT_SUSPECT` comes when the paper does not
  print the words of the abstract, when it stops in the middle of a sentence, when it
  holds keywords, dates, an address or a licence, or when it is very long. On 272
  papers we had not used before, these warnings and `VAL_AUTHOR_UNCHECKED` named 92
  papers instead of 215, and 82 of them had such a mistake; before, it was 111. The
  extracted data are the same.
- `VAL_ABSTRACT_SUSPECT` has new reasons: `other_text`, `no_sentence_end` and
  `length_gt_4000`. The reasons `cross_boundary` and `length_gt_2500` are gone.
- In Standard mode, `FRONT_TAGGER_FLAGGED` comes when the model for the first pages
  holds its answer for more likely wrong than right, or when bibr found a fault in it.
  Before, it came below 90% confidence.
- `bibr serve` does not start when `JOBS_TTL_SECONDS` is below 1. With such a value,
  a finished job was gone before its client could fetch the result. Remove the
  setting for the default of one hour, or set the time you want.
- `bibr serve` answers `408` when no part of a request body arrives for 60 seconds,
  or when an upload does not finish arriving within 10 minutes.
  `bibr batch --serve-url` sends such a paper again. bibr 0.9.6 and older record it
  as failed (`http_408`): update the client, or run the batch again with
  `--retry-failed`.
- `POST /papers/jobs/status` and `POST /papers/jobs/results` take bodies up to
  1 MiB. The 500 ids they accept need about 18 KB.
- With `PIPELINE_RESTART_WORKERS=true`, async jobs that still wait in the queue when
  the worker dies stay `queued` and run on the new worker. Before, all of them
  failed with it. The papers in work still fail with `503`, and so do the waiting
  ones when no new worker is ready after 10 minutes.
- `docker-compose.yml` gives `bibr serve` 40 seconds to stop, so that open requests
  (`POST /papers/extract`) can finish. With Docker's default of 10 seconds it was
  killed. The server does not wait for async jobs: they end when it stops, and have
  to be sent again.
- The mode switch and preset selector of the web demo are off while papers are read
  on ZeroGPU. They changed the page only: the GPU worker keeps the startup
  configuration.

### Fixed

- **`bibr serve` keeps taking uploads.** Clients that stopped sending or trickled
  bytes indefinitely in the middle of an upload could block all others until they
  hung up. After a clean-up of `/tmp` had removed the server's upload folder, every
  upload failed until a restart; the server now makes the folder again, and refuses
  to write, sweep, or delete inside a folder replaced by a symlink or another user.
- **Large inputs hold up the other requests of `bibr serve` less.** Large JSON
  bodies on the two bulk job routes are refused, and the step that looks for the
  title and authors in very long HTML, XML, ePub and Word files is faster and runs
  beside the other work.
- Malformed requests get `400` instead of `500` or `503`: JSON that is nested too
  deeply, half an emoji in a job id, a table name or an option, and a form with a
  character set that cannot be read. Half an emoji in a file name is replaced with
  `U+FFFD`; before, the status of that job could not be read.
- **The web demo shows the settings it uses.** After somebody switched the mode or
  chose a preset, other pages still showed the old settings, also after a reload. So
  a paper could go to a cloud LLM, OCR endpoint, or Crossref while the page said
  something else. The page is now up to date after a reload, shows endpoint URLs and
  Crossref enrichment, and reads no paper while the page shows stale settings.
- Choosing another file in the web demo stops the paper that is still being read.
  Before, its result came up beside the name of the new file.
- `save_paper` and `save_references` of the MCP server keep the old file when the new
  one cannot be written, for example on a full disk, and leave no part of a file
  behind that blocks the next try. A file with a second hard link, or in a folder
  that takes no new file, is written in place as before.
- The REST API reference now documents the two bulk job routes
  (`POST /papers/jobs/status` and `POST /papers/jobs/results`) alongside the upload
  timeout and worker-restart behaviour.
- **The corresponding author is the one whom the paper names.** bibr missed them when the
  contact line is a heading, stands in a box beside the text or behind the references, or
  is only a star in the list of authors, and gave some addresses to another author. In a
  test on 443 papers that bibr had not been adapted to, the right authors were marked in
  97.1% of them instead of 95.5%, and 89.9% of the addresses were found instead of 87.4%.
  Formats that were still missed there (of Springer, Nature, BMC, BMJ and JMIR) are read
  now, too.
- An address that spells no author goes to the one it is printed for: behind the name in a
  list of all authors, behind the number of an affiliation that only one author has, or
  behind initials ("B. M.: sepa45@x.org"). The second address of an author no longer goes to
  a coauthor. In 299 manuscripts from PsyArXiv, 12 addresses stood with the wrong author, and
  22 authors had none although the paper prints it.
- Authors, addresses and the contact line of a title page are rows of their own where
  each is printed in its own text box, or the addresses are numbered. Some ran together,
  and an address or the corresponding author was missing. E-mail addresses that the page
  breaks before their last part ("jdoe@west. ac.uk") are read whole.
- The second e-mail address of an author no longer goes to another author. In
  "Corresponding author: Ana Lindqvist, ana1@gmail.com, alindqvist@uni.edu", bibr gave the
  second one to somebody without an address and marked them as corresponding too.
- The reference list of a scanned paper holds fewer invented lines (`--ocr` and `--xl`).
  When a page is scanned a little askew, the box of a reference cuts the line above or
  below it in half. The OCR model made up the rest, so a wrong DOI stood in front of the
  next reference, or a reference was listed twice. This concerned 27 of 90 papers
  in a test with imitated scans. The number of references is now right in 81% of them,
  before in 79%.
- Numbers with "11" in a table stay whole. In some fonts the two ones stand far
  apart, and bibr read "0.311" as "0.31 1" and "11.4" as "1 1.4". This concerned
  about one table in 40, in journals of Dove, BMC and SpringerOpen.
- A comma in a table stays with its number or word. In some fonts bibr read "1,614" as
  "1 , 614" and "adults," as "adults ,". This concerned about one paper in ten, mostly
  in its texts.
- PDFs made with "Microsoft Print to PDF" and the font Calibri keep all their letters.
  bibr read "attention" as "aƩenƟon" and "after" as "aŌer", up to 1,800 times in one
  manuscript. This concerned 2 of 300 manuscripts from PsyArXiv.
- The last row of a table keeps its decimal points and commas. When the detected
  table ended in the middle of that row, bibr read "0.855" as "0 855" and "2,4" as
  "24". This concerned about one paper in 200.
- A table that goes on over the page is one table also when it is printed sideways, and
  when only a note says so ("(Continued)"). bibr exported each part as a table of its own
  in 18 of 787 papers.
- A row that a page break leaves alone stays in its table. When only the column names
  fitted on a page, the table lost them and its title, and a last row alone on the next
  page was missing. This concerned about one manuscript in 55.
- A table keeps its title when its label stands on a line of its own ("Table 2."), when
  the caption is printed up the page, and when it opens the page like a page head. 28
  tables in 23 of 787 papers get their title.
- A page head that the layout model takes for text on one page no longer stands in the
  middle of a sentence. This concerned most papers of JMIR's journals.
- An abstract printed without a heading stands in a section of type `abstract`. The new
  layout of the *Frontiers* journals prints none: `metadata.abstract` was right, but the
  sentences stood in the section of the title. In 300 papers, 98% of the sentences of
  such abstracts are in the right section now, up from 82%. A section headed "Abstract"
  that had lost its type gets it back.
- An abstract in XL mode no longer starts with its heading. The 2B model copied
  "Abstract", "Resumen" or "RESUMO" along with the text in 18 of 720 papers. In two
  others it gave a line of bibr's own prompt in place of the abstract.
- **Text that a paper prints twice stays.** bibr took a line that stands on two pages for a
  running head and left it out: the answers of a questionnaire, check boxes, prompts, or a
  reference that the supplement lists again. This concerned one manuscript in 18. Such a line
  is now a running head only near the edge and at the same height of two pages.
- A saved web page that does not name its encoding keeps its accents. It is read as
  windows-1252, and as a Central European, Baltic or Turkish encoding only when its
  letters fit one of those clearly better. The parser's guess, used until now, was
  wrong for 72 of 112 papers written this way. The encoding a page names is found
  anywhere in the page, and a UTF-8 page with a few foreign bytes keeps its letters.
- `REF_LLM_API_KEY` follows the rule for the other keys: bibr no longer sends it over
  plain `http://` to a public host unless `LLM_ALLOW_INSECURE_HTTP=true`. A run with
  `--refs ref-llm` stops before the first paper; a run that only reviews references
  goes on with its local ones.
- The same rule holds for the addresses that the libraries of OpenAI, Anthropic, Google
  and Groq read from the environment on their own, such as `ANTHROPIC_BASE_URL`. An XL
  run stops before the first paper and names the variable.
- `bibr doctor` shows the reference settings a Standard run uses, and says when a
  configured server is not used. It asks for `REDIS_PASSWORD` where the server would
  refuse to start without it, and warns about a `REDIS_URL` it cannot read.
- "Created with BioRender.com" below a figure is no longer listed as a link. An
  address with a path (`BioRender.com/m3o0ecx`) still is.
- **ORCID iDs stand with the right author.** An author could get somebody else's iD when
  the iDs stand in a list below the authors, in front of the names or on the names
  themselves, and when two authors share a family name. In 1,160 published papers this
  happened to five authors, and now to none. bibr also finds iDs in a list that is set in
  two columns, in author notes where the iD stands some lines below the name, and behind
  names with an affiliation letter ("Berga,b"). In manuscripts, an iD behind a numbered
  affiliation or an email address goes to the author with that affiliation or address, and
  names and iDs set in two columns go together in their order. A list of iDs printed before
  the references is no longer read as one of them.
- **A paper no longer gets the DOI of a work it cites.** The layout model takes the first
  or last line of some pages for a running head, also in the list of references, and
  bibr read the DOI in it as the paper's own. This concerned about one in 50 manuscripts
  from PsyArXiv. A DOI that a template prints where the real one will stand
  ("10.1073/pnas.XXXXXXXXXX") doesn't count either.
- **Manuscripts keep all their authors.** bibr could leave out an author in a numbered
  list ("3. Ada Kell"), in a list with an institution behind each name ("Ada Kell,
  Norland University") or in front of an affiliation number, and read the words in
  brackets behind a name as one more author ("Ada Kell (Norland Nation)"). Authors in such
  lists could have another author's affiliation or none. When a manuscript opens with its
  own citation or with the heading "PREPRINT", bibr no longer misses its authors. When it
  prints its title page a second time, before the supplement, the authors and their
  addresses are in the text again. The word "correspondences" in an abstract no longer
  makes every author a corresponding one.
- **A web address in the reference list no longer ends it.** When the layout model took
  such a line for a heading, the references behind it were missing.
- **A paper's own volume and pages.** Standard mode left `metadata.volume` empty for two
  of three papers, although most print it on their pages: "BMC Psychology (2026) 14:1934",
  "J. Clin. Med. 2026, 15, 9498". bibr now reads the volume, the issue and the pages or
  article number from the running heads, and the journal when it found none. A line about
  another work ("Reprinted from ...") is left out, and a value that was found is never
  replaced. `SELF_CITATION_METADATA=false` turns it off.
- The citation under a heading that says only "CITATION", as Frontiers prints it, is read
  like one after "Citation:".
- An article number is no longer replaced by the pages of the PDF printed after it
  ("9(1): 12, pp. 1-20" is article 12, not page 1). Pages from 1 without an issue
  ("2026, 7, 1-16") count the PDF as well and are left out.

**Sections and headings**

- The text of a letter below "Dear Editor," is body text (`section_type` `intro`). In many
  letters it had no type. A list of "Author ORCIDs" is a note about the authors
  (`endnote`), and dates ("Published: July 24, 2026") and versions ("Reviewed preprint
  v1") never belong to the part printed above them.
- "Transparency and openness", which psychology journals ask for, is
  `data_availability`. In Standard mode it could be an acknowledgment. "Case report" and
  "Case presentation" below the abstract or introduction are `method`, as in PubMed. A
  list of abbreviations has no type (`unknown`): it could count as discussion.
- **Headings nest as they are printed.** In a paper without section numbers bibr put
  every heading between two parts on level 2: the subsections of "Participants"
  stood beside it, and the "Method" and "Results" of each study beside "Study 1".
  bibr now reads the level from the way a heading is printed: its size, its weight,
  italics, capitals, and whether it is centred. So the third level of a manuscript in
  APA style is found, too. That needs a PDF with a text layer. Scans, papers that number
  their headings, theses with chapters, and papers that print parts and subsections
  alike are read as before.
- **More headings are found.** The layout model can take a heading for a line of text, for
  a running head when it stands at the edge of the page, or for the title of a second
  article. It can also draw one box around a heading and the text below it ("Funding" over
  "None."). What followed then counted as part of the section before. bibr now knows a
  heading by its type: the paper prints its other headings in it, but not its text.
- A line of the text at the top or bottom of a page is no longer left out as a running head.
- The text of a manuscript below its title printed a second time, as APA style asks for, is
  the section "Introduction".
- The square that some journals print before a heading ("■ RESULTS") is no longer part of
  it, and an answer with a box to tick ("☐ Yes") is no heading.
- A heading and the first subsection right below it ("Methods" over "Study site") are
  two headings where print shows it. bibr read some of them as one, "Methods Study
  site". A heading that the layout model cut into two is one.
- A numbered study inside a part ("3.1 Study 1" under "3 Experiments") is a subsection
  of that part, not a part of its own.
- A subsection of a subsection takes the `section_type` of the part it lies in, as a
  subsection of the part did before: "Build self-efficacy" under "Results" and "Concrete
  experience" is not typed as methods.
- A statement on the use of AI ("Generative AI statement", "Declaration of generative AI
  and AI-assisted technologies in the writing process") is end matter
  (`section_type` `endnote`). Some were filed as part of the methods or the discussion.
- The Introduction stays whole when a box or a margin column ("Highlights",
  "Key points", "Keywords") is printed beside it. The text after the box was filed
  under the box. An introduction without a heading gets its own section when it
  follows a box such as "To cite this article" on the first page, or the end of an
  abstract in a second language on the second page.
- **Labels of the page are no longer sections.** An article type or a badge printed
  around the title ("RESEARCH ARTICLE", "Open Access"), an author's name and the
  line with the dates of submission ("Received: … / Accepted: …") stood in
  `section`, mostly without text, in about half of 112 recent papers. An article type,
  a badge or another short line in capitals over the title ("VIROLOGY") is now left
  out, as running heads are. A name in the byline, a line with dates or an unusual
  article type is a row in `text`; a name that signs the text, as at the end of a
  letter, stays a heading. Affiliations printed under the names stay in the section
  for affiliations.
- A running head or a copyright line that the layout model takes for a heading no
  longer cuts a section in two. A disclaimer on a cover sheet is not taken for the
  title.
- Headings are spelled as printed when a PDF cuts them into pieces ("DATA AVA ILAB
  IL ITY STATEMENT") or repeats them with the number of the outline ("4Conclusions
  4. Conclusions"). A title that breaks after a slash is joined without a space.
- An answer in the line of its heading ("Funding None.") is the text of that
  section. A pull quote that repeats a sentence of its page is read once.

**Statements**

- Statements printed below a heading "Declarations" are its subsections instead of
  standing beside it. "Author contributions" and "Acknowledgments" printed as the
  first words of a paragraph get their own section, headed by the label as printed.
  So do statements in the margin column under "OPEN ACCESS" on the first page.
  Statements that close a subsection of the discussion or an appendix stand at the
  level of the discussion or appendix, not inside it.
- Statements hold less text that does not belong to them. The address of the
  corresponding author is no longer read as a funding or interest statement. A
  "Disclosure" that says only that the funder had no role, or that the account is
  honest, is not joined to the "Conflicts of Interest" beside it. An ethics statement
  printed inside a methods paragraph, and a funding statement printed inside the
  acknowledgments, come without the sentences around them. How participants were
  informed, and what is said of the care or the death of the animals right behind the
  approval, stays with it. A paragraph of the discussion is no longer added to the
  ethics statement of the paper.
- A statement no longer begins with the telephone number, the e-mail address, the
  link or the other statement that is printed in front of it in the same paragraph.
  bibr recognises "Declaration of Conflict of Interest", "Conflict of interest
  disclosure" and "Disclosure of interest" as labels. A paragraph on conflicts of
  interest is no longer given as the funding statement.
- A passage about honesty, privacy or theory, or the caption of a figure ("Figure 1
  Theoretical Model"), is no longer given as the ethics statement of a paper that has
  none. This concerned 14 of 600 manuscripts from PsyArXiv. In six others such a passage
  stood beside the statement.
- More statements are found: "Data, code, and materials availability" after the
  reference list, approvals by an animal care and use committee, and labels printed
  in a column of their own ("Financial support: Conflict of interest:"). Informed
  consent named as one topic of a list is no ethics statement.
- Many manuscripts print no data statement but say in one sentence where their data are
  ("All data and materials are available at https://osf.io/..."), for example in the
  methods, the author note or the abstract. `metadata.data_availability` now gives this
  sentence. It also counts when it offers only code or materials. What the sentence beside it
  holds back ("The raw data cannot be shared") is part of the statement, too. Of 590
  manuscripts from PsyArXiv, 282 had no data statement, and 77 of these have one now.
- A statement holds each of its paragraphs once. A paper with several studies often
  prints the same sentence for each of them ("All participants gave informed consent"),
  and bibr repeated it. This concerned about one manuscript in 25.
- Standard mode reads the funder and the number in "USDA-ARS center project
  6026-10700-001-000D" and "GSK study identifier: [218585]". A number from a source
  it does not recognise ("a fellowship (CD-5678) from ...") is no longer given to the
  funder named in the sentence before.
- **Funders.** Standard mode finds more of the funders that a statement names, and lists
  fewer names that are none. "Ministry of Science, Innovation and Universities" is one
  funder; it was read as two. Projects ("through the GRIPBOT project"), those who got the
  money ("a grant of the Alpine Trust to Harbour University"), places and authors are no
  longer funders. Grant numbers stand with the right funder more often. In 200 new papers
  bibr found 89% of the funders in the publisher's XML (86% before), and gave 79% of the
  grant numbers to the right one (75% before). It read 91 of 133 statements without a
  mistake (65 before).

**References and citations**

- Reference lists keep every entry. In 112 recent papers bibr finds all 5,999
  references of the publishers' files (11 were missing), adds one entry too many
  instead of 14, and points every reference to its row in the text. A date of access
  or the number of the next entry no longer sticks to a DOI or a link.
- Standard mode puts more parts of a reference in the right field: the proceedings
  after "In:" and the book after "(Eds.)" are the `container` and no part of the
  title, the 14 in "5:14" is a page, and the 7 in "Front Med. (2020) 7." is the
  volume. The full stop printed behind a title or a journal ("Nat Med.") is left
  out, except where a list writes short forms with it ("Nat. Med.").
- The reference list of a PDF whose pages are turned (`/Rotate`) is read as it is
  shown.
- More citations are linked to their reference. Citations of the forms "Zeni et al.,
  (2020)", "Vorms and colleagues (2022)", "Perea et al.'s (2018)", "Arnheim
  (1954/2004)" and "(Lee, 2015a; 2015b)" are read, a book without authors is found by
  its editors, and an organisation by its whole name, also with "n.d.", or by its
  initials. So is one by a name with a letter such as "ỳ" or "ễ" ("Nguyễn et al., 2020").
  A citation that a page break cuts in two is linked, and a reference whose
  number could not be read takes the one between its neighbours' numbers.
- **More citations in the text are found, and fewer go to the wrong reference.** In 165
  papers that nobody had looked at before, 99.0% of the citations are linked to the right
  reference, before 97.8%. 106 of 164 papers have no mistake there, before 82.
- Every place that cites a work is a row of its own. A sentence that cites a work twice
  gave one row in `xref`. Now each citation has a row, with its own `start` and `end`.
- Papers that cite with numbers in parentheses get more of their citations. Once a paper
  has shown that it cites this way, "CRISPR-Cas9 (47)", "(PHQ-9; 58)" and "the disease
  stage (17–19)" count too. Raised numbers with only spaces between them are read as a
  list, and so is a list that a column or page break cuts into several pieces.
- More citations by author and year, most of them in Standard mode: names with the
  initials in front ("Fu, Z., J. Silver, and A. Berg"), citations in running text ("as
  reported in Kell et al., 2012, the …"), brackets that are never closed, organisations by
  the short form that their entry prints, and a work that the list gives one year earlier
  or later.
- Citations in figure and table captions and in footnotes are linked for PDF, Word
  and web pages too: by author and year, in square brackets, as raised numbers, and
  as "ref. 12". Numbers in parentheses are read there when the text cites only with them.
  The figures, tables, equations, sections and supplements that a caption or a note names
  ("Groups as in Table 1", "see Table S4") are linked as well, but not a figure or table
  that comes from another work.
- Fewer links to a wrong reference. Powers of ten ("[10−4, 10−1]"), values ("SE =
  [3, 3, 3]"), list labels ("groups: [1] A, [2] B"), numbered names ("IPV1, IPV2"),
  the numbers in a compound's name and the compound numbers of a review are no
  citations. Nor are the digits of gene names ("ABA2", "aao1,2,3") in a paper that
  cites in brackets. Of several works by the same first author in one year, the citation
  goes to the one whose authors come in the order named.
- Nor are the steps of a scale ("(1–5)"), ranges to try out ("[1, 8], [2, 8], [1, 6]"),
  kinds of ICC ("ICC (2,1)"), degrees of freedom behind a space ("F [1, 13] = 5.2"), the
  numbers of a list ("(1) age; (2) sex") and decimals that lost their space ("were.67").
- In PDFs, the marks of affiliations on the first two pages, and those of the
  corresponding author and of equal contributions, are no longer exported as
  references from the text to a footnote. The notes themselves stay in `footnote`.
- "FIGO stage" and "TBLC" are no references to a figure or table, and a line that only
  names a supplementary file ("Supplementary Material 1.") refers to nothing. A raised
  citation number behind "Table 1" is no part of the table's number.

**Authors, journal, date and licence**

- **The PDF of a short article can print its neighbours in the issue, too.** The first
  page starts with the references of the article before, and the last one ends with the
  start of the next article or with a notice of the journal: 31 of 82 recent papers in
  *Emerging Infectious Diseases*. bibr named an author of the article before as the
  first author, or left title, authors and abstract empty. It also took the neighbours'
  sentences, headings, pictures and references for the paper's own. Now it leaves these
  parts out, and the warning `NEIGHBOUR_ARTICLES_DROPPED` says so.
- A review that prints its search strategy ("#1 AND #2 AND (sleep OR …)") in an appendix
  keeps its title, authors and abstract. bibr took the strategy for the title of a second
  paper and left all of them empty.
- So does a manuscript that prints its numbered addresses as large as its title. bibr took
  the address for the title of a second paper (3 of 200 manuscripts on PsyArXiv).
- And so does, in Standard mode, a paper with a supplement, an extended abstract, a list of
  words that the participants read or the reports of its reviewers in the same file.
- Where a manuscript has its abstract on a page of its own, bibr reads it there. It could
  take a statement, a word count or the highlights from the pages before for the abstract
  (10 of the same 200).
- More abstracts are complete in Standard mode. An abstract is read on past a box beside it
  and over the end of a column or a page, and a statement for the public behind it is left
  out. Of 520 papers whose publisher gives the abstract, 480 are right instead of 454.
- A letter or an editorial without an abstract gets none. In 66 of 74 such papers Standard
  mode took the opening of the text for the abstract, and the text then stood under a
  heading "Abstract" that nobody had printed. This still happens in 11 of them.
- More authors of manuscripts in Standard mode. A list of authors in double spacing is read
  to its end, "Reed, A., Heron, B. C." gives two authors instead of up to four, and a title
  page with one card for each author (name, ORCID iD or e-mail address, university) gives
  all of them.
- Cleaner titles of manuscripts in Standard mode. The running head, a label such as "Title:"
  and the number of a footnote are no longer part of the title, a title printed twice is read
  once, and a first word that was missing is there. A note as large as the title ("This
  manuscript is under review") could leave a paper without title, authors and abstract.
- **Letters and editorials that name their authors at the end.** Standard mode reads the
  names below the last paragraph, with their addresses. It left such papers without
  authors, or without addresses. In 90 letters and short papers that nobody had looked at
  before, 304 of the 387 authors are right, before 273, and no paper got worse.
- Cleaner titles of manuscripts in Standard mode. The running head, a label such as "Title:",
  a short title or a note below ("Running title: ...") and the number of a footnote are no
  longer part of the title, a title printed twice is read once, and first words or a second
  line that were missing are there. More manuscripts have a title at all, also those without
  a title page, and a published version cited above the title no longer takes its place. A
  note as large as the title ("This manuscript is under review") could leave a paper without
  title, authors and abstract.
- More affiliations and e-mail addresses. Affiliation lists at the end of an article are
  found in more places: in Nature's journals, where only the page footer points to them, in
  PNAS, where the letters of the ORCID icon stood in the byline, and in BMJ journals when the
  list's heading was read as a loose line. Such papers had no affiliation at all. Lists
  that narrow columns break up are read as one list, a marker that cannot be read no
  longer drops the affiliations after it, and an address printed beside, below or
  above a name goes to that author. Affiliations are also found when a dash follows
  their number ("2−Department"), when several stand in one line ("Departments of
  ¹Medicine and ⁴Surgery") and when the numbers stand in front of the names ("¹Ada
  Kell, ²Omar Moss"). In the same 112 papers 40 authors get an affiliation they lacked
  and 15 a complete one, and 14 addresses are new; none is lost.
- The postal address for correspondence is no affiliation of its own when it only
  repeats a listed one with its street.
- **Authors get their addresses in more journals.** JAMA, The Lancet and the CDC's
  journals name the people of each address in brackets behind it ("Department of
  Epidemiology, University of ... (Kell, Moss)"), the World Journal series in front of
  it. bibr left most of these authors without an address. In 34 papers from these
  journals that nobody had looked at before, 83% of the authors now have the right
  addresses, before 14%. The names at the top of page 2 are read when a byline goes on
  there, and a single address behind "Author affiliation:" goes to all authors. A
  misprinted name in the list counts as the one author it comes close to.
- Authors get the affiliation of the raised letter behind their name also when it
  follows a post ("Medical Student") or when another author shows no letter. The
  address in "Edited by ..." is no affiliation of the authors.
- The corresponding author of Springer papers is taken from the envelope printed
  beside the name.
- **Papers that print their title page in two languages.** Most Chinese journals, and many
  German ones, print title, authors and abstract in English as well. Standard mode could
  not choose between the two versions and left all of these fields empty, in 23 of 101
  papers in Chinese, German, French, Portuguese and Spanish. Now it takes the version whose
  author list it can read whole, or, for a guideline that is signed by a society and names
  nobody, the version whose title it has read. It also reads the names under a Chinese
  title, and the author for correspondence from the notes of a Chinese title page and from
  the address under "Korrespondenzadresse" at the end of a German paper.
- In standard mode the journal ("PNAS 2026 Vol. 123") and the year ("(2027) 59:5") are
  also read from the head or foot of the page. "Science Advances" is no longer cut to
  "Science".
- The "Key Points" printed after an abstract stay out of it when they go on over a page
  break.
- An abstract ends where its own text ends. In MDPI papers with "Highlights" it went on
  with the keywords, the editor and the dates (11 of 45 papers). The title of a
  translation no longer stands at its end, nor do keywords under a heading of their own.
- What each author did stays out of the abstract when a manuscript prints it behind the
  names ("[Writing – original draft]"). An abstract is no longer replaced by the "Plain
  Language Summary" behind it when bibr misses its text at first.
- An abstract is read whole when it goes on over the page or is set in two columns above
  the text, as the CDC's journal prints it. bibr stopped at the end of the page or of
  the first column, or read the start of the introduction with it. The same holds for a
  manuscript with its abstract on the second page: when the page breaks off in the middle
  of a sentence or before "Methods", bibr no longer leaves out the rest. A note above the
  abstract ("This is a preprint of ...") and a list of highlights stay out of it.
  the first column, or read the start of the introduction with it.
- The last keyword of a manuscript is no longer lost. Where the keywords are the last
  text on the title page or below the abstract, standard mode often left out the last
  one, in 1 of 12 manuscripts with a list of keywords. bibr now completes them from the
  printed list.
- Authors are found where the letter of their affiliation stands right behind the name
  ("Qianᵃ"). bibr read "Qiana", or took the whole list for an address: one manuscript
  had 3 of its 39 authors. In 787 papers this finds 47 more authors and loses none.
- A list of names that was taken for an address is the author line when nothing else is.
- Authors stay apart where the page draws a line between their names instead of printing a
  sign or a number, as Wiley's newer layout does. The text of such a page reads "Ada Berg
  Carl Dahl", and bibr could only guess where the first name ended.
- Author manuscripts from PubMed Central get their journal, volume, issue, pages and year
  from the line "Published in final edited form as:" above the title, or at least the
  journal from the foot of the page. Most of these fields were empty.
- The licence of a PDF is found much more often: in 315 of 316 recent open-access
  papers, before in about a third. Until now it needed a version number ("CC BY 4.0")
  on one of the first two pages. Now a licence written out in words ("under the terms
  of the Creative Commons Attribution License") counts too, and so does one on the last
  pages. The version comes from the text or from the link behind it; without either,
  `license` is "CC BY". A licence that is named for a figure, for data or in a
  reference is not taken for the paper's.

**Figures and tables**

- Captions of figures in PDFs are read to their end. A caption printed in two columns
  under its figure is one caption, and the sentences under its title, a note ("Note.",
  "Panel A:") and the paragraphs that go through its panels ("(A) …", "(B) …") are part
  of it. Before, the second part went to the body text or the footnotes. A label on a
  line of its own ("FIGURE 7") stays with its caption when the layout model takes that
  line, or both, for a note, a heading or text.
- A figure whose label stands on a line of its own ("Figure 1") takes the text below it as
  its caption, and the "Note." under a figure belongs to the title above it. Manuscripts
  in APA style and author manuscripts print them so. The label was the whole caption, and
  the rest went to the body or to the references.
- More figures in PDFs have their caption. bibr finds it when it stands in the
  margin, when the layout model takes it for body text or a note, and when the legend
  is on the page before or after ("See legend on previous page"). The figures on the
  last pages of a manuscript take their captions from the list of legends before
  them.
- On a page where figures and captions take turns, bibr sees whether the captions
  stand above or below their figures, and gives each caption the figure on that side.
- Lists of abbreviations and of additional files are text, one entry per paragraph,
  not tables. A piece of a figure is no longer exported as a table. In the 112 papers
  5 tables have no label, 34 before.
- Parts of one table on several pages are joined when their columns fit. A label or a
  title printed apart from its table is found, a line of body text beside a title is
  no longer added to it, and a heading inside a table is not repeated in the body.
- Notes at the break of a long table ("(Continued)", "Continued on next page") and "(See
  figure on next page.)" stay out of the text. One article in 13 had them, and some stood
  in the middle of a sentence.
- A page of charts whose panels are marked with single letters is no longer taken for
  a scan.
- With `--ocr` and `--xl`, figures keep their labels. The OCR model sees only what is
  inside a box of the layout model, and the box of a caption often leaves out its label,
  such as "FIGURE 1" on a line of its own in Frontiers journals. Where the PDF has a text
  layer, captions now come from there, as in standard mode. `Table 1` no longer comes
  out as `Table I` in such a paper, and a picture such as a forest plot is no longer
  exported as a table. In 103 papers in which captions had gone wrong, 480 of 489
  figures have their label, 378 before.

**Words and signs**

- A word that a PDF breaks at a line end is joined or keeps its hyphen as the rest of
  the paper prints it: "microrobots", "neuroimage", but "pro-angiogenic". A plural is
  spelt like its singular. Before, only a dictionary decided, which knows few names and
  technical terms. This needs the PDF's text layer. Where the paper does not print the word a second time, "-related",
  "-induced" and similar endings usually keep their hyphen.
- Words that a PDF sets close together get their space: whole lines of some Taylor &
  Francis papers were one word ("tointerpretcautiously"), and Wiley's papers lost the thin
  space before a unit ("24h", "50μm"). In 512 recent papers more than 1,100 spaces came
  back, in 79 papers. A number whose digits stand in groups ("11 360") stays one number.
- A sample size with a space in it is read whole: "n = 11 360" was `n = 11`. The same goes
  for the thin space that LaTeX sets behind a comma in a formula: "N = 14, 393" was
  `N = 14` in about one manuscript in 60. Lists of numbers keep their spaces.
- A hyphen at a line end that waits for the next word keeps its space: "pre- and
  post-test", not "pre-and post-test" or "mesoand micro-level".
- Chinese and Japanese text no longer has a space at every line end ("自我 效能" for
  "自我效能"), nor between the letters of a line that the PDF stretches to the column's width.
  Citations in the wide brackets of Chinese journals ("［1-3］") are linked to their
  reference: 11 of 23 Chinese papers had not a single citation linked.
- Letters with accents are read in Elsevier papers that set them with TeX's fonts ("Müller"
  was "M€uller"), and where a PDF draws the accents of a line after its letters
  ("Ćurčić").
- Signs that some publishers' fonts name wrongly or not at all are read as they are
  printed: Greek letters, `·`, `→` and `=` in journals of the Royal Society of
  Chemistry, brackets, `+`, `=` and `−` in some Nature journals, `±` and `−` in
  Hindawi journals, `≥` and `©` in PDFs with Advent's fonts, Greek letters in Frontiers
  journals ("β-blocker" was "b-blocker"), `=`, `×` and `+` in JCO Precision Oncology
  ("N = 674" was "N 5 674"), `≥` and `≤` in MathematicalPi, the decimal point and the
  slash in formulas set with TeX, and the Greek letters and brackets of MathTime.
- The raised ring that TeX papers print for a degree sign ("30 ◦C") is `°`. The tick
  and the cross that a table draws with Wingdings are `✓` and `✗`, not "ü" and "û".
- Joined letters such as "ff" are read when a font gives another letter for them
  ("eRects" for "effects"). Italics and bold type no longer stop at them.
- `title_formatted` marks only letters that are printed so. In two of five papers that have
  this field, it had italics and raised letters in the wrong places ("Th<sup>e</sup>
  ro<i>le of the</i> …").
- A raised citation number after a full stop ("sites.16 Country") ends its sentence. So
  does a list of them with only a space between, as BMJ's journals print it ("activity.10 11
  Findings").
  Before, some of these sentences were joined to the next one, and the number could
  start the next sentence or stand in a row of its own. A sentence no longer ends inside
  a word ("Huatuo" / "GPT-o1") or behind the letter of a panel ("(D)").
- In Chinese and Japanese papers a sentence also ends at the full stops ("。") that the
  sentence model misses. In 23 Chinese papers it missed one in five, so that two or more
  sentences stood in one row of `text`.
- Icons and other glyphs without a meaning are dropped from titles, headings,
  abstracts and footnotes as well, and counted in `TEXT_LAYER_PRIVATE_USE_DROPPED`.
- The line numbers of more manuscripts stay out of the text. bibr left them in where the
  manuscript came from Google Docs ("prediction error 61 62 63 increases"), had wide
  margins or a long supplement without line numbers, or showed a chart or many formulas on
  the page, and on pages with only a few lines: a title page, the page of a figure, the end
  of a section ("202 Figure 3. ..."). The numbered rows of a table in such a manuscript keep
  their numbers.
- A text box no longer takes pieces of the line printed above or below it. Where the edge
  of a box ran through that line, bibr read its commas and low letters: ", , , †Adjusted for
  age", or "g . ." from "Fig. 1." in front of the caption. A line of the box itself is read
  whole: a DOI at the lower edge was "htt//di/101017/s0033". In 645 recent papers this
  changes 188, most often a note or a caption. In 13 of 420 papers such pieces also gave
  every reference of a page the text of the whole page.
- A printed line that two text boxes both hold is read once, in the paragraph, caption, note
  or reference it belongs to. Where the boxes of the layout model overlap, it stood twice in
  the text, often in the middle of a sentence: "… at the lake. Boats were counted from Boats
  were counted from the shore." This concerned one paper in five. A paragraph or a reference
  that two such boxes hold between them is one again, and a heading no longer opens the text
  below it as well. When one of the boxes cut letters off the line ("terfrau, A. (2018)" for
  "Musterfrau, A. (2018)"), the whole line stays.
- The last letters of a line are no longer lost where its text box is a little too narrow:
  a letter or a full stop ("a survey of pupi"), a short word ("Table" for "Table 4"), or the
  last digit of a DOI. Nor are the first ones ("oe, J." for "Doe, J."). In 3 of 10 papers
  this concerned a line or more.
- Words whose letters stand far apart have no spaces in them ("LI M ITATIONS A N D FU TU R E
  DIR EC TIONS"), and the last word of a line no longer runs together with the first one of
  the next ("design strategiesof gels").
- More names keep their accents. Some publishers, ACS and Frontiers for example, have
  combining signs in their fonts and draw them after the word: "Bermudez, ́ M." is now
  "Bermúdez, M.", and "Gutie ́ rrez" is "Gutiérrez".
- An author line is read also when the PDF's font lacks some of the raised numbers behind
  the names. The page then prints empty boxes for them. bibr left such a line out, and the
  paper had no authors.
- A printed line that no text box of the layout model holds is read, where it was missing
  from the text before: a line at the edge of a paragraph, an abstract, a reference, a note
  or a caption, or a heading. This was so in 14% of the manuscripts from PsyArXiv, where it
  is mostly the DOI at the end of a reference, and in 3% of the other papers.
- `credit_roles` names the CRediT role "Writing – review & editing" also where a paper
  prints "review, and editing", "review, editing" or "reviewing and editing". This is for
  all modes.

**Evaluation**

- `evaluation.grobid_tei` (converter 1.1): in one of GROBID's typed blocks, only
  the sections whose heading fits get the type. "Publisher's note" no longer
  becomes a conflict of interest statement.

## [0.10.0] - 2026-12-24

A release for scanned papers, tables and long runs. bibr reads scans as they
are printed and puts more of the numbers in a table under the right column name.
Standard mode fills in institutions and reads the title page of Word files.
`bibr batch` publishes its results every 10 minutes while it runs. OCR and LLM can
now be turned on separately with `--ocr` and `--llm`; `--xl` still means both.

New installations work again: those of bibr 0.9.5 made since 15 December 2026
fail on every paper, because they get `tokenizers` 1.0.0.

Of 300 new papers, 98.0% passed our check of title, DOI, author names and reference
list in standard mode (bibr 0.9.5: 94.3%). In 87.7%, the title, the DOI and all author
names were right and no reference was missing or extra (82.0%). No main measure became
clearly worse. All results are on the
[limitations page](LIMITATIONS.md#on-300-new-papers).

**When you upgrade**

- Python 3.11 needs to be 3.11.5 or later.
- The first run can take up to a minute longer, because bibr writes new
  optimized model graphs. With an NVIDIA GPU on Linux, or on Apple Silicon,
  `--ocr` and `--xl` also download PaddleOCR-VL 1.8.
- Papers in the OCR cache are read again once. If you pin `CACHE_VERSION` for
  `bibr serve`, change it.
- The export stays at schema 13.0. Text IDs can change when you process a paper
  again.
- A custom LLM client needs the method `extract_research_integrity`. Enrichment
  sidecars from older versions have to be made again before you replay them.

### Added

- Choose OCR and LLM extraction independently. Use `--ocr` for scanned
  PDFs, `--llm` for LLM extraction, or `--xl` for both. Use `--no-ocr` to
  read the PDF text layer even when an OCR backend is configured. The
  Python API also accepts booleans for `ocr` and `llm`.
- Standard mode fills the `institution` and `department` of each `affiliation`
  row, which it left empty. Local rules split the printed string. The
  institution is the top-level organisation: a university, hospital, company or
  agency. It stays empty where the string prints only a department or a place,
  or runs two names together. XL mode still asks the LLM.
- Standard mode reads the title, authors, affiliations, abstract and keywords
  of a Word file (`.docx`) with the front-matter tagger, as it does for a PDF.
  Before, it took the title from Word's heading styles, read no authors, and
  marked the export with `FRONT_MATTER_NOT_READ`. The title page can be
  ordinary paragraphs, a table, text boxes or content controls. A name or title
  that stands only in a header, a comment, deleted or hidden text or the file's
  properties is not used, so a blinded manuscript keeps an empty author list.
  The first Word file now needs the tagger's model, as a PDF does: `bibr chew`
  and `bibr batch` download it (about 0.3 GB) where it is missing, and stop with
  a message when they cannot. Runs with an LLM, and PDFs, read as before.
- An example export for programs that read bibr's JSON, with the values they
  should get from it: `valid/reader_contract.json` and
  `expected/reader_contract.json` in `tests/fixtures/schema_conformance/`.
  The output guide now says that the first row of a table's `contents` is
  the header, that `header_rows` counts rows of `html`, and that the
  `text_id` of a reference can be null.
- Official Google Colab quickstart notebook (`notebooks/colab_quickstart.ipynb`)
  with Python 3.13 `uv` setup, automatic CUDA/CPU ONNX Runtime selection, a
  warm local `bibr serve` daemon, single- and multi-file upload with bundled
  JSON/BibTeX/Parquet download, and resumable Google Drive batch
  extraction with DuckDB queries.
- Public-hosting controls for `bibr demo`: `DEMO_PUBLIC_NOTICE` (warning banner,
  redacted server-log filenames, and hidden local-CLI controls when mode is
  locked), `DEMO_MAX_PAGES`, `DEMO_QUEUE_MAX_SIZE`, `--no-browser`,
  in-place model warmup (`DEMO_WARMUP=true|background`), live per-page layout
  progress reporting, and opt-in ZeroGPU support (`DEMO_ZEROGPU=true`).
- Hugging Face Space scaffold (`spaces/huggingface/`) running Standard mode on
  CPU by default with image-baked model weights (`preload_from_hub`) and
  automated release/Space-sync workflows (`.github/workflows/hf-space.yml`,
  `.github/workflows/release.yml`, `scripts/ci/sync_hf_space.py`).

### Changed

- `bibr batch` now publishes Parquet and JSONL+Zstd results about every
  10 minutes while papers finish, not only after 1,000 papers or at the end.
  A run that is killed outright (out of memory, a power cut, a removed container
  or Colab machine) then repeats the papers since the last publication, not all
  of them, as long as the output folder survives. Slow runs leave more, smaller
  parts.
- A bibr process on a CPU needs 0.6 to 0.8 GB less memory. The optimized model
  graphs in `~/.cache/bibr/ort_opt` now keep their weights in a second file,
  which bibr maps instead of copying it. The first start after the update
  writes these files once, which can take up to a minute longer on a slow disk,
  and removes the ones they replace. On processors without VNNI, 2.3 GB of old
  files stay until a later update writes new ones. You can delete the folder
  while bibr is not running.
- Long-lived processes give freed memory back to the system: a warm `Chewer`,
  the demo and the MCP server after each paper, a `bibr serve` worker when no
  request is left running, and every pipeline once when it closes, so a one-shot
  `bibr.chew()` leaves less behind. The `bibr serve` worker, the demo and the
  MCP server also limit glibc to two malloc arenas, as `bibr batch` does.
  `PIPELINE_HEAP_TRIM=off` and `PIPELINE_MALLOC_ARENAS=0` turn these off.
- When bibr writes a new optimized model graph, it removes those that nobody
  has used for 30 days. Graphs of former models and versions stayed for good.
- The default PaddleOCR-VL recognizer moves from 1.6 to 1.8 on vLLM and
  Apple Silicon MLX. The default served model name is `paddle-ocr-vl-1.8`.
- Standard mode uses ruling lines from the PDF to find the header rows and
  column spans of a table.
- The website now shows how sample sentences, references and table cells
  appear in JSON. Start with the sample in the Hugging Face Space, open
  the Colab notebook for a batch or follow the local installation guide.
- The web demo puts the sample first, keeps the public upload notice beside
  the file picker and enables Extract once a paper is selected.
- Python 3.11 users now need 3.11.5 or later so all installations can use
  Soup Sieve 4 or newer. Python 3.12 through 3.14 remain supported.
- The optional demo now requires Gradio 6.34.0 or newer, removing its
  dependency on orjson.
- The byte response cache and Crossref JSON cache now share a Redis backend
  as separate classes. Code that checks for `ResponseCache` with `isinstance`
  should check for `RedisResponseCache` separately when it accepts both.
- Custom clients implementing the `LlmClient` protocol need
  `extract_research_integrity`, the method used for integrity statements.
- Enrichment replay now checks the ordered resolver sources and lookup
  budgets. Regenerate older enrichment sidecars before replaying them
  with current settings.
- JATS and DOCX display math now appears once in `equation`. Use
  `paragraph_id` for reading order. Inline math stays in `text`, and
  subsequent text IDs can change when reprocessing a paper.
- DOCX footnote and endnote references now follow the sentence containing
  the mark. Multiple sentences can cite the same note in one paragraph.
- The checkout, installation examples, Colab validation and primary CI jobs
  now default to Python 3.13.
- PDFium workers now compress large page images with lossless LZ4 when
  that reduces the bytes sent to the server. Text validation skips repeated
  Unicode category lookups for common characters.
- PDF inspection reuses character records and checks word spacing only
  where a correction is possible. Pages without tables can check text
  coverage in bulk. PDFium workers collect cyclic garbage less often.
- In Standard serving with CUDA, PP-DocLayoutV4 resizes pages directly
  into one GPU batch, even when page sizes differ. If GPU memory runs out,
  smaller retries no longer pad back to the original batch size.
- On Apple Silicon, install `bibr[metal]` to use MLX for supported Standard
  models. Layout sampling uses a Metal kernel and ModernBERT computes local
  attention in overlapping windows.
- On CPU, install `bibr[openvino]` and set `BIBR_OPENVINO_LAYOUT=fp32` to
  try OpenVINO for layout detection. ONNX Runtime remains the default.

### Fixed — what bibr reads

- **Scans are read as printed (`--ocr` and `--xl`).** The OCR model writes
  raised numbers, symbols and most statistics as LaTeX, such as
  `Smith\(^{1,2}\)`, `\(p < .001\)` and `$7.96^{**}$` in tables, and bibr kept
  that in the text. Most authors of a scanned paper had no affiliation,
  citations printed as raised numbers were not linked, and table numbers with
  stars were no numbers. bibr now reads what the page prints and keeps which
  characters are raised or lowered (`text[].formatted`). It also drops the
  ORCID icon behind a name, which the model reads as "iD". In a test on 112
  scanned papers with `--ocr`, the share of affiliations that match the
  publisher's rose from 27% to 76%, that of author names from 93% to 99%, and
  that of linked citations from 80% to 94%. Display formulas stay LaTeX.
- **Surnames end where the paper prints their end (`--llm`, `--ocr` and
  `--xl`).** The text of a PDF joins a name and the raised letters behind it, as
  in `Marshalld,e`. The LLM sometimes kept such a letter (`Omera` for `Omer`) or
  took the end of a name for one (`Madalis` for `Madaliso`): in one test, 7 of
  1,737 authors. With `--llm` and `--xl`, bibr now checks these surnames against
  the raised letters on the page. On scans, it also recognises the ORCID icon in
  front of a raised letter, which cost a surname its last letter, and no longer
  drops the authors of a paper in which every name carries such a letter.
- **Formulas in PDFs are read with the right letters.** In many PDFs that Springer
  and BioMed Central published in 2026, the font of the formulas names wrong
  letters. bibr read `F(1, 23) = 14.98` as `𝐹𝐹𝐹𝐹𝐹 23𝐹 𝛼 𝐹4𝛼98`, and in some
  papers single digits as letters, without a warning. It now reads what is
  printed. In a sample of 63 papers from these publishers, this concerned 11.
  Styled letters become plain ones: `𝑝 < .001` from Word's equation editor is
  now `p < .001`, which a search or Metacheck finds. This holds for every mode
  that uses the text of the PDF.
- **Words and numbers are complete in PDFs from Hindawi, the Royal Society of
  Chemistry and Frontiers.** Fonts of these publishers can draw "fi", "ff" or "Th"
  as one glyph, for which the PDF names only the first letter, a private code or
  nothing. bibr read `signifcant`, `signicant`, `dierent` and `Te`, so a search
  for these words missed them. In a few Hindawi papers a digit was lost as well:
  `<0.001` became `<0.00`. Of papers from 2022 to 2026, this concerned 22 of 57
  from Hindawi, all 34 from the Royal Society of Chemistry and 6 of 46 from
  Frontiers.
- **Greek letters and signs from Symbol fonts are read.** Some PDFs give only the
  code of such a letter. bibr left it out or read a Latin letter: `ηp² = .47`
  became `p = .47`, which looks like a p-value, `ηg² = .12` became `g = .12`,
  `50 μA` became `50 A` and `α = .025` became `a = .025`. The minus sign of
  another font was lost in the same way, so that `r = −0.55` became `r = 0.55`.
- The header of a table ends where every column has a name. Before, the first
  rows of data often counted as header, or a second line of names as data. A
  first row that leaves columns without a name belongs to the header too: a
  title over several columns, column numbers such as "(1) (2) (3)", or the
  caption. Of 691 tables whose header rows the publisher marks, 96% get the
  right number instead of 80%. On the 300 new papers, `--ocr` and `--xl` rose from
  86% to 97%; standard mode was at 96% before and stays there.
- **The columns of a table keep their names.** In Standard mode, a caption printed
  close above a table got mixed into the names of the columns: "Number of
  profiles" became "a e t Number of profiles". A word of a name could also land in
  the column beside it, as in "Mean score P" and "value" for "Mean score" and "P
  value". Of the numbers in the tables of 112 papers used in development, 93% now
  stand under the right name instead of 76%; on the 300 new papers, 93% instead of
  87%. With PaddleOCR-VL (`--ocr` and `--xl` on NVIDIA GPUs and
  Apple Silicon), a caption that the OCR model takes for the first row of a table is
  its caption again.
- Table cells no longer hold an invalid character (U+FFFE) where a word is divided
  at a line end. In Standard mode, one in four papers had one. It stopped three of
  Metacheck's p-value modules in R, on 29 of 420 papers.
- **Lines at the edge of a text block are read whole.** Where the edge of the box
  that the layout model draws ran through a line, bibr lost its commas, full stops
  and low letters ("Therapy for" became "Therafor", `F1,109` became `F1109`) or its
  capitals ("References" became "eerences"). This happened about once per paper.
- Words in papers from Science Advances no longer get a second hyphen
  ("SARS--CoV-2"), which also stood in surnames of their references.
- Statistics in APA's journals keep their signs. The fonts that print `=`,
  `<`, `−`, significance stars and Greek letters in these PDFs number their
  glyphs, so `p < .001` was read as `p .001` and `Z = −2.10` as `Z = 2.10`,
  without a warning. bibr now reads the PDF's own list of glyph names. In the
  page text of 899 of these articles, p-values with their sign went from 3,232
  to 21,324. APA's newer PDFs, where `<` was read as `,` and `χ` as `v`, are
  repaired as well.
- A glyph with no character mapping that sits at code 2 is treated like any
  other: OCR reads its text, or the standard route shows it as U+FFFD and counts
  it in `TEXT_LAYER_GLYPHS_UNMAPPED`. bibr took it for a line-end hyphen and
  dropped it, so "Kučera" became "Kuera". Tables now mark such a glyph at codes
  2 and 3 too. In a text block that also has a word divided at a line end, any
  glyph with no character mapping is still left out.
- References get the right type more often, and with it the right entry type in
  BibTeX, RIS and CSL-JSON files. "hypothesis" and "synthesis" no longer make a
  reference a thesis. An article with a volume and a page or article number
  stays a journal article when its title says "conference", "workshop" or
  "thesis". Journals called "Proceedings", such as PNAS, are no longer
  conference papers. A chapter printed with the editors of its book is a book
  chapter. With `--refs llm` the LLM names the type, as before.
- The abstract keeps its first words where the front-matter model starts it in the
  middle of a sentence ("presented an opportunity" for "COVID-19 presented an
  opportunity"), in about 1 of 100 papers.
- The corresponding author is marked in more layouts: a note that reads "Author
  to whom any correspondence should be addressed", a surname of two letters, a
  name in the block below a lone "Correspondence", one starred name with two
  e-mail addresses, and a star in the author list that the paper explains
  nowhere.
- Affiliations are linked when their numbers follow a degree such as "FRCSEd",
  and when their raised letters follow a symbol or stand together ("Ada Kell,†a",
  "Bea Moss,cd").
- Journal of Cognition and other Ubiquity Press journals print only the
  corresponding author's address on page 1 and list everyone's affiliation at
  the end. bibr gave the address on page 1 to every author. It now reads the
  list. An author without a readable entry there gets no affiliation, except the
  corresponding author, who keeps the address on page 1.
- The parts of an affiliation are read for Tel Aviv University and for addresses
  in Fairfax, Halifax and Sfax. Their names were taken for a telephone or fax
  number.
- The country of an address is read for about 80 more countries and territories,
  such as Guinea and Malawi, and where it is printed as "U.S.A.", "Kingdom of
  Saudi Arabia" or "Hong Kong SAR". `city` held all or part of it. The city of an
  address in Colorado ("Denver, CO") no longer ends with a comma.
- The yin-yang sign (☯) that PLOS prints for equal contribution, and the
  sentence after it, no longer stay at the end of the last affiliation, where
  they hid its country.
- The text of an affiliation read from publisher XML no longer starts with
  registry IDs (ROR, GRID, ISNI). Where the XML tags the institution, city and
  country and prints nothing between them, bibr puts commas there.
- Standard mode no longer takes the label "ARTICLE HISTORY" for a second author
  list, which left a paper without title, authors and abstract. Labels in
  capitals ("EYE OPENER") and contribution codes ("ABCD 1,2 Ada Kell") are no
  longer read as authors, and the numbers behind a code are linked as
  affiliations.
- A name printed with a non-breaking hyphen ("Pak-Hin") is no longer split into
  two authors in Standard mode.
- Repeated institutions in interleaved bylines stay with the correct
  authors. JATS authors without an affiliation link no longer inherit an
  institution explicitly claimed by another contributor.
- The conflict-of-interest statement no longer includes the publisher's note
  "Springer Nature remains neutral with regard to jurisdictional claims" that
  follows it in many papers. (Standard mode)
- A caption of a figure or table keeps the line with its label when the layout
  box cuts that line off, as in many Frontiers papers. (Standard mode)
- Ranges of citations, figures, tables and equations are also read when the journal
  prints a minus sign, a figure dash or a non-breaking hyphen in them: "(3−5)" links
  references 3, 4 and 5.
- Where two references with the year in brackets run together, each keeps its own
  authors and its DOI. The first authors of the second reference stood at the end of
  the first.
- A mention such as "Figure 3" points to the right figure or table in more
  papers where bibr missed the printed label. In a PDF, a figure without a
  caption takes the label printed next to it. A figure or table that still has
  no label gets the links to a number when its labelled neighbours leave no
  other choice. Its `label` then stays empty and
  `extraction.diagnostics.xref_tier` says `position`.
- Award numbers go to the same funder in every run. When a statement named a
  funder by its short name, by its full name and then by both together, the
  numbers of the last mention went to one entry in some runs and to the other in
  the rest.
- Standard mode no longer reads papers differently on x86 processors without
  VNNI instructions (AMD before Zen 4, many Intel processors before 2021).
  ONNX Runtime clipped sums inside the INT8 text models at 16 bits there,
  which joined sentences, changed section labels and lost years. bibr now uses
  exact kernels on these processors, which need more CPU time. Processors with
  and without AVX-512 can still differ in a few sentences and references.
- On a CPU, a paper's subject field and section types no longer depend on the
  papers `bibr batch` or `bibr serve` reads at the same time.
- Long table cells stay whole when several XML, Word or PDF papers are read
  at once. Some cells were cut to 50 characters in `table[].html`.
- HTML, PDF and JATS tables keep row-spanning values in their original
  columns when a row ends early.
- DOCX uses chart fallback images, skips deleted pictures, keeps panel captions
  with their picture group and preserves captions for missing or dropped images.
  EPUB prefers the package's own attributes over
  duplicates from extensions. OCR preserves unbalanced LaTeX text wrappers.
- Appendix subsections attach only to preceding roots. Introduction recovery
  respects the selected front-matter record, and corrected header links no
  longer duplicate body URLs.
- Reference detection handles repeated row labels and missing page numbers.
  Front matter selection tolerates sections with unknown confidence.
- JATS citations keep their original targets when a reference fails to
  parse. Numeric ranges respect list boundaries and repeated labels.
  Numbered LLM batches also reject unreliable positions during recovery.
- JATS links to sections, display equations and supplements retain their
  XML targets through export. A broken ID leaves the target empty.
- Nested navigation no longer interrupts HTML or ePub parsing. Tables
  inside figures keep their cells and captions.
- DOCX hyperlinks in multi-sentence paragraphs keep their source sentence.
- PDF word joins across regions preserve formatting and source boxes on
  both sides of the break. The OCR disk cache rebuilds older entries on use.
- Styled math symbols with combining accents could interrupt text extraction
  for the rest of a page. The OCR cache version now excludes affected results.
- Malformed cross-references no longer hide dangling links or count as
  resolved bibliography entries.
- PDF region exports accept legacy font weights such as `normal` and `bold`.
  Unrecognized weights leave the field empty and the paper still exports.
- PDF pairing checks the XML root, including UTF-16 JATS. A nested article
  inside an unrelated XML document no longer hides a standalone PDF.
- Reference verification skips incomplete matches and invalid IDs. Blank
  locator fields from a service no longer erase parsed values.
- Repeating reference consolidation preserves the distinction between
  printed DOIs and DOIs supplied by a registry. A search match can fill
  gaps without gaining permission to overwrite printed fields later.

### Fixed — running bibr

- New installations read papers again. `tokenizers` 1.0.0, released a day after
  bibr 0.9.5, lacks a method that bibr needs, and every paper failed with
  "Sentence segmenter failed to load". bibr now asks for a version before 1.0.
  A daily check installs bibr as the README says and reads the sample paper.
- Counting the header rows of an HTML table takes a moment instead of up to
  hours when its markup has very many `<thead>` tags that never close.
- A table that lists many numbers in a bracket that stays open on the line, such
  as "31 (1, 4, 7, …", no longer holds up a run.
- A power cut just after a Parquet part was published could leave an empty
  file. An empty `paper` file kept `bibr batch` from resuming; an empty file of
  another table went unnoticed until the results were read. Parts now reach the
  disk before they get their names.
- `bibr batch` removes the temporary `tables/.bibr-shard-*` folder that a
  killed run left behind.
- Batch runs now record success after shard publication. Resume restores
  missing verdicts, retries unpublished papers, and detects changes to
  companion PDFs. A torn UTF-8 ledger line no longer stops recovery.
- Parquet readers take every table from the same committed paper version.
  Batch runs reject incompatible output layouts before processing papers.
- `bibr export-json` excludes batch logs, validates exports before writing
  and selects the latest version of each paper from JSONL shards.
- Python batches expose `results.by_input` to match every input path to
  its outcome. Paired files still produce one paper. Pass `pair_pdf=False`
  to process every path independently.
- Machines with and without AVX-512 can share a home directory. They now keep
  separate optimized model graphs. A graph written on the one kind gave empty
  papers on the other.
- On Windows without the right to make symbolic links, the sentence splitter
  now runs the same INT8 graph as on Linux and macOS and keeps it between
  starts. It fell back to the original model, which is slower, was prepared
  again at every start and split a few paragraphs differently.
- Setup reports the local server URL for both MLX backends and shuts down
  the test server even if displaying its status fails.
- The front-matter tagger rejects malformed ONNX output before it can assign
  the same score to every tag. The CRF decoder rejects gaps in padding masks,
  and the reference segmenter checks that token windows overlap.
- Crossref fetches fresh metadata when a shared cache entry contains malformed
  JSON or a non-object value, or when Redis setup fails.
- Anthropic batch jobs retain all results for requests supplied by generators.
  An invalid batch ID or malformed saved manifest now stops resumption before
  a duplicate batch can be submitted.
- LLM calls tolerate malformed provider usage counters, propagate cancellation
  across concurrent requests and close HTTP pools even if limiter shutdown fails.
- Model provenance reports explicit overrides per run, even when the selected
  revision matches a cached default. Tree models reject malformed index arrays
  before inference.
- Standalone paper and section classifiers now honor changes to the model,
  revision, device and runtime between calls, including re-enabling a model.
- Cancelling layout, streaming OCR or paper assembly now settles outstanding
  work and releases prefetch handles. A caller handling an unrelated exception
  can still finish streaming OCR.
- Per-run OCR profile overrides select the matching served model. ONNX layout
  retains fixed-batch padding when GPU preprocessing falls back to CPU resize.
- The server releases the original upload even if a worker updates its
  request. A failed page resize cancels earlier pending layout submissions.
- `bibr inspect` and the extraction summary keep reporting findings when
  an export contains a malformed issue severity or processing note code.
- An immediate PDF parse failure no longer leaves document and front-matter
  coroutines unawaited.
- Enrichment replay rejects malformed completeness values, row collections
  and identifiers with `ArtifactReplayError` before clearing the pending flag.
- Evaluation reports now count the OCR backend, LLM model and field states
  recorded by current exports, with fallbacks for older results. Core
  checkpoints and run sidecars no longer count as separate predictions.
- CLI help and examples now distinguish reported statistics from equations
  and show how to read partitioned batches or export per-paper JSON.
- The help for `bibr references`, the Python API and the MCP tool no longer
  promises notes about retractions, which bibr does not check for.
- The limitations page now has scores for Standard mode, and the docs state
  the disk space and memory bibr needs.
- Malformed authoritative resolver searches now fall back to Crossref.
  An empty result still counts as a clean miss.
- A late worker can no longer reverse a cancelled or failed job or replace
  a successful result. Redis also enforces retention limits when reclaiming
  lost jobs.
- Closing a GPU batcher settles requests already collected for the next
  batch, including those waiting on a retry.
- Remote batches count request time toward readiness and polling timeouts.
  The submission deadline stops retries while accepted jobs finish.
- Server and demo warmup use the selected run mode and reference parser.
  Standard mode loads the front-matter tagger even when the base setting
  is off, and disabling references skips the NER parser.
- The optional LLM response cache distinguishes message roles, boundaries
  and structured content. The new key skips older entries, so the first
  run after upgrading can make fresh provider calls.
- A failed geometry model switch can no longer return the previous model.
  The reference parser honors runtime changes and per-run ONNX CPU options
  even when a parser is already loaded.
- Papers with unfinished formula or table recognition carry
  `OCR_SPECIALIST_FAILED`. The OCR and serving caches skip these papers
  so the next run can retry. A successful retry within the same batch
  still allows caching.
- Serving now uses the deployment's reference settings for both cache
  lookup and extraction. If you pin `CACHE_VERSION`, change it on upgrade.

## [0.9.6] - 2026-12-25

New installations read papers again. Nothing else has changed since 0.9.5.

### Fixed

- `tokenizers` 1.0.0, released a day after bibr 0.9.5, lacks a method that bibr
  needs. In every new installation, every paper failed with "Sentence segmenter failed
  to load". bibr now asks for a version before 1.0. Upgrading to 0.9.6 also repairs an
  installation that already has this problem.

## [0.9.5] - 2026-12-13

### Added — Schema 13.0, furniture URLs, Zstd Parquet/serve transport, and specialists

- **Schema 13.0 (`bibr-export-v13{,-reader,-core}.schema.json`):** Promoted the
  canonical export contract to Schema 13.0 with lossless Zstd Parquet as the
  default corpus/table archive encoding (`bibr tables`, `bibr batch`), native
  Zstd response compression and bulk extraction support in `bibr serve`, and
  uniform `url[].where` provenance (`"body"`, `"references"`, `"table"`,
  `"furniture"`).
- **Running header/footer (`furniture`) URLs:** Added `add_furniture_links()` in
  `bibr/structure/annotation_links.py` to emit deduplicated explicit-scheme and
  `www.` URLs from detected page headers and footers (journal homepages, CC
  licenses, publisher links, clickable PDF `/URI` targets) tagged with
  `where="furniture"`, while skipping URLs already owned by body, reference, or
  table rows and never synthesizing links from bare DOIs. On a 120-paper diverse
  multilingual validation cohort, macro `url_exact_f1` jumped from `0.7585` to
  `0.8857` (+12.72 pp; `url_norm_f1` `0.7866` → `0.9176`).
- **Text-layer math and table specialists:** Added auto-downloaded ONNX
  specialists for `--ocr text-layer` standard mode — Pix2Text MFR 1.5
  (`strangelab/pix2text-mfr-1.5-onnx-cache@876b9db2`) for display equations and
  TATR v1.1 (`Xenova/table-transformer-structure-recognition-v1.1-all@76c3afa1`)
  for table structure, alongside zero-ML PDF ruling-line table structure,
  multi-row spanner header flattening (`" / "`), math-font glyph repair, and
  JATS+PDF multimodal fusion.
- **Reusable Colab & Drive validation workflow:** Added
  `scripts/colab_validate.py` and `scripts/check_model_contracts.py` for
  IPv4-safe multi-worker GPU extraction over Colab SSH, Drive artifact sync,
  resumable isolated runs, and offline/online ONNX manifest contract checking.

### Changed — PP-DocLayoutV4, front-matter tagger v3.1, and GPU/ONNX acceleration

- **Front-matter tagger v3.1 (`scienceverse/bibr-front-tagger@3af857ad`):**
  Retrained from scratch on a clean balanced corpus (31,008 items, zero
  holdout overlap) with exact `O(log T)` partial-field marginal CRF at
  `max_length=4096` followed by low-LR multilingual + English replay polish
  (268.7 MB row-wise INT8-embedding ONNX bundle, contract v2), paired with
  `assemble.py` guards for bilingual CJK/Latin title splits, conference
  category/presenter title-tail bleed, overlapping `doc_title` byline
  deduplication, and zero-author Cyrillic/Japanese presenter recovery.
  Validated across 5 validation cohorts (506 PDFs, offline text-layer standard
  mode; 5/5 pass zero-regression gating): 200-paper PMC JATS cohort pass rate
  `99.5%` (+2.0 pp), `keywords_f1` `0.9884` (+1.41 pp), `affiliation_sim`
  `0.9516` (+1.51 pp); 100-paper multi-publisher JATS cohort pass rate `99.0%`,
  `abstract_rouge_l` `0.9854` (+1.38 pp), `affiliation_exact_rate` `0.9350`
  (+4.40 pp); 48-paper psychology cohort `100%` (`first_author` `1.0000`);
  38-paper publisher cohort `100%`; 120-paper diverse multilingual cohort
  `authors_fullname_f1` `0.9979`, `affiliation_exact_f1` `0.7752` (+2.72 pp),
  `author_affil_pair_f1` `0.7158` (+3.10 pp).
- **PP-DocLayoutV4 default & Tranche 3 v2/v2.2 ONNX/GBM models:** Switched
  default layout detection to `PP-DocLayoutV4` (`scienceverse/bibr-layout-onnx@4b2f0ed6`)
  with V4-specific front-matter, sidebar, and margin-rescue guards; promoted the
  verified Tranche 3 v2/v2.2 ONNX/GBM model pins (`section-classifier-v6`,
  `parser-v8`, `ref-line-tagger-v2`, `ref-text-segmenter-v2`,
  `statement-tagger-v2`); and bumped vLLM to `0.35.0` with
  `scienceverse/bibr-extract-qwen35-4b-dflash` (`k=11`).
- **GPU/CPU throughput (`bibr/speed`):** Added zero-copy GPU uint8→NCHW bicubic
  layout resize via ORT IOBinding, True-FP16 chain propagation and fixed-batch
  tail padding for `PP-DocLayoutV4`, reused CUDA IOBinding in MFR decoding,
  background-compiled ORT C++ `TreeEnsemble` GBM acceleration, native Apple
  Silicon MLX backend and opt-in OpenVINO, PDFium worker pooling, and
  vectorized NumPy table/segmenter hot paths (reaching ~3.0 papers/s per GPU
  worker and ~4.8 papers/s with 3 workers on RTX 5090).

### Changed — make local standard mode the default and introduce XL mode

- Promoted the local, no-LLM pipeline (previously `fast` / `lite`) to the
  default **standard** mode (`PIPELINE_MODE=standard`, `--standard`,
  `mode="standard"`, Schema 12.6 `extraction.settings.mode = "standard"`), and
  renamed the LLM + OCR pipeline from **full** to **XL** (`PIPELINE_MODE=xl`,
  `--xl`, `mode="xl"`, `extraction.settings.mode = "xl"`).
- Changed `PIPELINE_MODE`'s default from `auto` to `standard`, so an API key
  such as `GOOGLE_API_KEY` in the shell no longer switches a plain `bibr chew`
  run to cloud/LLM extraction unless you opt in (`--xl`, `PIPELINE_MODE=xl`,
  `bibr setup`, explicit `--llm` / `--refs llm` / `--ref-seg llm`, or
  `PIPELINE_MODE=auto`).
- Stopped emitting `LLM_SKIPPED` in `extraction.warnings` during standard-mode
  runs; `extraction.settings.mode = "standard"` records the run mode and
  `FieldScope.standard_mode` tracks `funding` `not_attempted` states directly.
  Legacy `LLM_SKIPPED` warnings from older exports remain recognized by
  `bibr inspect`, `bibr batch report`, `build_field_states`, and the demo UI.
- Kept `fast`, `lite`, and `full` as backwards-compatible input aliases across
  the CLI (`--fast`, `--lite`, `--full`), `PIPELINE_MODE`, Python API, REST
  API, and `PaperExportReader`.

### Changed — paper classifier v2 (multilingual hierarchical model)

- `scienceverse/bibr-paper-classifier` is updated to v2 (`a1d0b7f2`), a
  multilingual hierarchical multitask classifier on `jhu-clsp/mmBERT-small`
  (512-token context, task-specific multi-layer attention pooling, L1-conditioned
  L2 head, and a 272 MB row-wise INT8-embedding ONNX bundle). It predicts all
  8 canonical paper types (including `corrigendum`, `erratum`, and `retraction`),
  all 6 OECD L1 domains, and all 36 L2 subdomains from structured document
  context (`doc_context_v2`: title, page-1 article-type banner, journal,
  keywords, bucketed document structure stats, section headings, abstract, and
  opening body excerpt when the abstract is absent or short), while keeping
  legacy `title_abstract_v1` bundles supported.
- Added `ML_PAPER_CLASSIFIER_L1_MIN_CONFIDENCE` (default `0.0`) to optionally
  gate OECD L1/L2 predictions below a minimum confidence threshold, and pinned
  `Dockerfile.serve` to the v2 revision (with offline `mmBERT-small` /
  `MiniLM` encoder configs and the 6 remaining default runtime models baked
  into the image).

### Changed — performance, schema 12.6 consumers, and dependencies

- **Performance & memory:**
  - Deduplicated and content-hash cached the 34.4 MB `mmBERT` `tokenizer.json`
    shared by `paper_classifier_v2` and `ner_parser_v7` (saving ~1.3–1.65 s per
    CLI run and ~150–250 MB RSS in `bibr serve` / `bibr batch`).
  - Added `select=` field projection, HTTP/2, explicit connection limits, and
    per-key singleflight coalescing to `CrossrefClient.prefetch_works_by_doi()`
    (10–30× smaller bulk payloads and cache entries), plus HTTP/2 and limits on
    `RorClient`.
  - Shared `page_cache["char_styles"]` between PDF text-layer passes, skipped
    char-style extraction on invisible scanner OCR layers, cached per-object
    font metadata, pruned script-offset scans around font-size changes, and
    switched `styled_text_in_box` to `_IndexedRecords._get_line_runs()`.
  - Made `pandas`/`pyarrow`/`numpy` lazy on `bibr.export` / `Result`, lazy-loaded
    `bibr.__version__` and `wordfreq`, cached `read_dotenv()` by file stat,
    and switched Parquet `_Table` assembly to columnar `pa.Table.from_pydict`
    (`import bibr` dropped to ~18 ms; warm fast-mode extraction on the sample
    paper dropped from ~18.4 s to ~7.0 s).
  - Length-sorted batches before `ServePipeline`'s `GpuBatcher`, added small
    length-sorted CPU micro-batches for section classifier / NER / statement
    tagger ONNX sessions, set `inter_op_num_threads=1` on CPU ORT sessions,
    skipped synchronous segmenter warmup on local CPU runs, overlapped
    `doc_layer` / `front_role` / `front_tagger` behind `segment_batch` in
    `ParseSegmentStage`, added local-window alignment and ASCII fast-paths in
    `StyleAligner` / `inline_markup`, and added a `str.find()` literal
    fast-path and match memoization in `SpanLocator`.
  - Skipped the HTML round-trip for rebuilt text-layer tables (carrying the 2D
    cell grid directly into `parse_media`) and defaulted OCR HTML table parsing
    to `lxml` (when `PIPELINE_HTML_PARSER` is not explicitly overridden);
    deferred per-micro-batch CPU/GPU ONNX arena shrinkage until the final
    micro-batch of each document; sent pre-encoded compact JSON bytes across
    `bibr serve`'s `multiprocessing.Pipe` (`PreEncodedJson`) to avoid pickling
    and re-encoding nested export dicts on `POST /extract`; and made
    `bibr.local.cli` lazy via PEP 562 `__getattr__` so `bibr --version` /
    `--help` no longer imports `rich` or subcommands.
- **Schema 12.6 JATS population & consumers:** Populated all 8 Schema 12.6
  publisher-XML fields live from JATS XML (`metadata.article_type`,
  `affiliation[].ror`, `funding[].funder_doi`, and the 5 omittable root tables
  `supplement`, `subject`, `contributor`, `review`, `review_text`, omitted when
  empty so non-publisher exports are unchanged), and wired Schema 12.6 fields
  and inline formatting (`title_formatted`, `abstract_formatted`,
  `text[].formatted`) across `bibr.Result`, `write_tables()` / `bibr tables`,
  `export/validation.py` (including PK/FK checks and `VAL_INLINE_FORMATTING`),
  `bibr inspect`, MCP `_text_row`, and the local Gradio demo app (with strict
  whitelist sanitization).
- **Dependencies, Docker & UX:** Added `filelock>=4.3.0` constraint (resolving
  30 CVEs), bumped safe non-major dependencies in `uv.lock`, renewed the
  upstream `vllm` / `setuptools<81.0.0` vulnerability exceptions in
  `ci/vulnerability-exceptions.toml`, pinned base image digests in
  `Dockerfile.serve` and `docker-compose.yml`, and upgraded `libc6`/`libc-bin`
  in `Dockerfile.serve` (resolving Trivy `CVE-2026-136270`). Updated
  `bibr/data/sample_paper.pdf` so `bibr chew --sample --fast --ocr text-layer
  --no-crossref && bibr inspect` finishes with 0 errors, 0 warnings, and 100%
  linked citations, and tagged routine notes (such as `LLM_SKIPPED`) with
  `(routine)` in `bibr inspect`.

### Fixed

- **Serve, batch, CLI & CI:** Checked `server.worker.ready` in `/ready`,
  stopped latching transient Redis init errors off forever, and closed readiness
  clients on lifespan shutdown; prevented `InferenceWorker.start()` from leaking
  an orphaned worker process when `stop()` races with a restart; reaped expired
  owner leases in `RedisJobStore.get()` so `bibr batch --serve-url` no longer
  hangs on a crashed replica; fast-rejected oversized `Content-Length` headers
  in `BodySizeLimit` and retrieved detached dispatch task exceptions; locked
  `_SessionStores` weakref cleanup and exposed `ref_seg` in remote MCP;
  tightened `_keyless_host()` against userinfo/path smuggling; escaped Rich
  markup in `bibr inspect` and `bibr batch`; preserved `model_fields_set` in
  `setup_wizard._reload_settings_in_place()` and demo preset restore; added
  model-override validation, `REF_GEOM_TAGGER_MODEL_ID`, and `"cached (...)"`
  status matching in `--dry-run`; preserved
  already-completed outcomes in `RemoteExecutor._drain()`; respected
  `CUDA_VISIBLE_DEVICES` in `_nvidia_vram_gb()`; caught `OSError` cleanly in
  `bibr tables`; ported runner disk cleanup and Trivy `timeout: 20m` to
  `.github/workflows/docker.yml`; kept `statement_tagger/runtime.py`
  self-contained (zero `bibr` imports); and fixed `test_field_decisions.py` and
  `test_paper_classifier_v2.py` (`_ExportWrapper(model).eval()`) CI failures.
- **Classifier v2 & inline formatting:** Fixed `RegionSummary.content` banner
  lookup, banner false positives on IMRaD headings, synthetic float/footnote
  pollution in `Headings:` / `Excerpt:`, inflated PDF `n_refs`, non-positive/NaN
  temperature guards, `oecd_confidence` clearing on L1 gate, and v2 ONNX export
  manifest parity; preserved digit-led scientific notation (`$10^{-3}$`,
  `$2^n$`) in OCR markup and text consolidation; matched `plain_text(styled)` in
  `PDFParser._styled_for_text`; improved `title_formatted` / `abstract_formatted`
  fallbacks across PDF/HTML/DOCX; fixed `StyleAligner` cursor-respecting window
  alignment and soft-hyphen tag splitting; narrowed `_ITALIC_NAME_RE` and
  preserved XML comment/PI `.tail` text.
- **Extraction, native parsers & providers:** Stopped splitting `"Experiments"`
  headings into `"Experiment s"`; enabled non-ASCII surname initials and
  pre-1900 narrative citations; fixed `RefLocator` Fallback 2 swallowing
  Fallbacks 3–5; prioritized proceedings/preprint/thesis/report/chapter in
  `_infer_bibtype`; hardened `normalize_doi` (`doi: `, `urn:doi:`, Unicode
  hyphens, balanced `)`), ORCID/email harvesters (left-of-name icons,
  checksum-invalid overwrite, mid-line `pg` false positives, French prose after
  ccTLD), CRediT shared-surname/diacritic author matching, and lone-surrogate
  guards in ONNX taggers; fixed JATS `colspan`+`rowspan`, graphical abstract
  precedence, `<corresp>` emails, structured `<string-name>`, and case-insensitive
  `ORCID`/`DOI` attrs; deduplicated HTML meta families, rejected non-DOI
  `dc.identifier`, fixed HTML comment anchor offsets, and filtered internal /
  `mailto:` links in HTML and DOCX (`<w:noBreakHyphen/>` preserved); omitted
  `temperature` for real OpenAI reasoning models (`o1`/`o3`/`o4`/`gpt-5*`);
  clamped `thinking_budget` for `gemini-2.5-pro`/`gemini-3-pro`/`gemini-3.1-pro`;
  updated `LLM_BATCH_MODEL` default to `claude-haiku-5-5` with `LLM_API_KEY`
  fallback and nested `ErrorResponse` unpacking; handled Crossref consortium
  `"name"` and `"given": null` authors; stopped retrying non-retryable LLM
  errors; dropped hallucinated out-of-range/empty LLM equations; propagated
  `CancelledError` across `gather(..., return_exceptions=True)`; fixed
  `VAL_APPENDIX_NESTING` false positives on `"I. Introduction"` / `"A Brief
  History"`, `Table S1` & Roman-numeral validation in `caption_matcher`,
  semicolon/abbreviation keyword splitting, and length-mismatched digit elision
  in `_printed_last_page`.
- **Additional extraction, JATS & DOCX accuracy fixes:** Shifted `PaperXref`
  offsets during `strip_citation_superscripts()`, re-anchored `PaperXref` spans
  after `finalize_text()`, and guarded empty/flattened-superscript citation
  spans against landing inside ordinary numbers (fixing 26/26 drifted xref
  spans across the validation cohort); made PDF `_script_style()` rotation-aware
  via `FPDFText_GetCharAngle`; hardened `affiliation_rules.py` against
  lowercase `"mit"` / `"us"` / `"uk"` / `"can"` false positives, US states
  captured as `city`, and `"Univ."` sentence stops; replaced hardcoded page `1`
  with first processed page(s) (and pageless fallback) in `identity.py` and
  `json_export.py`; fixed JATS appendix `<ref-list>` handling and split-paragraph
  `styled_source` slicing; preserved DOCX `<m:oMath>` / `<w:noBreakHyphen/>` in
  table cells and inline math, fixed above-figure caption pairing, and preserved
  inline formatting on DOCX footnotes and endnotes.

### Added — inline formatting in the export, schema 12.6 (additive)

- Italics, bold, subscripts and superscripts are kept. A `text[]` row that has
  any of them carries its text again in `text[].formatted`, marked up with
  `<i>`, `<b>`, `<sub>` and `<sup>` and with only `&`, `<` and `>` escaped,
  so that stripping the tags and unescaping gives `text` back exactly. `text`
  stays plain, so the `eq`, `url` and `xref` offsets into it are unchanged.
  The new `metadata.title_formatted` and `metadata.abstract_formatted` do the
  same for the title and abstract; both are omitted when there is nothing to
  mark. Italic or bold that covers a whole paragraph or title (a bold title, an
  italic abstract) is typeface, not emphasis, and is left out.

  The formatting is read on every route: from the fonts and baselines of a
  PDF's text layer (about 20 to 35 ms per page), from the LaTeX, Markdown and
  HTML marks in OCR output, and from the tags of JATS, HTML, ePub and DOCX
  (including MathML scripts). Each row's formatting is aligned onto the final,
  cleaned sentence text; a row whose source cannot be aligned closely enough
  gets no `formatted` value rather than a wrong one.

  The export moves to schema `12.6`. A consumer that validates with the 12.5
  strict schema needs the 12.6 schema.

### Added — what a publisher's XML declares, schema 12.6 (additive)

- Schema 12.6 also has room for what a publisher's XML declares beyond the
  text, so that bibr and metacheck share one paper format. The shape follows
  what metacheck's publisher-XML reader keeps and its modules read:
  - new root tables `supplement` (supplementary files: label, caption row,
    DOI, URL, file name, media type), `subject` (classified terms with their
    scheme, such as subject headings and open-science badges), `contributor`
    (editors and reviewers, who are not authors), `review` (peer-review
    documents) and `review_text` (their paragraphs, kept apart from `text`);
  - new `metadata.article_type` (the publisher's own article type, beside
    bibr's `paper_type`), `affiliation.ror` and `funding.funder_doi` (IDs the
    input itself declares; IDs bibr looks up stay in `affiliation_match` and
    `funding_match`).

  Each is omitted when the input declares nothing (the new tables are the
  only root keys that may be absent), so a 12.5 export is still a valid 12.6
  reader input and non-publisher exports are unchanged. The JATS native parser
  populates all of them when present, and consumers treat a missing table as an
  empty one.

## [0.9.3] - 2026-11-30

### Changed

- bibr's 4B extraction student is now the revision retrained from its base model
  on about 10,400 front-matter rows labelled from the JATS XML of 5,501 PubMed
  Central papers, from each repository's `front-rows-v1` branch: bf16
  `06651e93`, W4A16 `9c4d7ba2`, GGUF `7c51c0de` and MLX 8-bit `f4836df6`. With
  bibr starting it on 1,226 papers (scorer v7, an RTX 5090), its pass rate is
  0.920 against 0.901 for the previous revision (`9199424d`), +2.0 points [+1.0,
  +3.0]; affiliations score 0.907 against 0.893, the corresponding author 0.807
  against 0.505 and exact author names 0.973 against 0.961, and no scored field
  is lower. Two more papers come back with no front matter (11 against 9), and
  an issue number is given for 258 papers against 268. The W4A16, GGUF Q8_0 and
  GGUF Q4_K_M builds are each within half a point of the bf16 build's pass rate
  on the same papers (W4A16 +0.0 points on the 1,226 papers, GGUF Q8_0 +0.0 and
  Q4_K_M +0.4 on 550 of them), inside the −4 point rule. This revision was not
  trained on pointer answers: with `LLM_POINTER_OUTPUTS=true` bibr falls back to
  the verbatim authors call on 296 of 300 benchmark papers, so the flag, still
  off by default, only adds calls. `pointer-v1` keeps the previous revision's
  builds; the configuration guide shows how to run them. See [how the current 4B
  was scored](docs/guides/extraction-models.md#how-the-current-4b-was-scored).

- On a CPU the sentence splitter now splits each text in a call of its own
  (new setting `SEGMENTER_CPU_SUB_BATCH_SIZE`, default 1). wtpsplit pads every
  text of a call to the longest text in it, and on a CPU the padding costs more
  than batching saves. On 20 born-digital papers (1,080 paragraphs) the
  splitter took 41 s on four cores, against 91 s in the groups of 32 that bibr
  used up to 0.9.2, and 63 s against 143 s on two cores. A cold
  `bibr chew --fast` of one paper on four cores went from 14.6 to 12.6 s for a
  6-page paper, from 20.0 to 16.2 s for a 10-page one and from 25.0 to 22.9 s
  for a 19-page one, and a 20-paper `bibr batch` used about 12% fewer
  CPU-seconds. Every export of those runs was the same as before. A text's
  sentences now depend on that text alone; in a group, a break whose score sits
  at the threshold can come out differently when the texts beside it change, so
  on other papers such a break can move. CUDA sessions keep groups of
  `SEGMENTER_SUB_BATCH_SIZE` (32), and `SEGMENTER_CPU_SUB_BATCH_SIZE=32`
  restores the old grouping on a CPU. See
  [Sentence splitter calls](docs/guides/model-runtime.md#sentence-splitter-calls).

- A run that cannot use the machine's NVIDIA card no longer starts
  `nvidia-smi` to choose its memory mode. That is a run on an install with no
  CUDA build of onnxruntime and no torch, with no local LLM server of bibr's
  and a text-layer, cloud or URL OCR route; a default `bibr chew --fast` is
  one. bibr already planned such a run as if the card were absent, but asked
  for the card's size first. On a laptop whose NVIDIA card was asleep the
  question woke the card, which took 1.9 s at the start of every run. The
  memory mode chosen is the same as before.

- The evaluator's reference matching changed, and saved evaluations carry
  `metrics_version: 7` (there is no 6). Scores with versions 5 and 7 do not
  compare; re-score stored predictions. `ref_matching_f1` was wrong in two
  ways that no extraction could do anything about:
  - **Gold references with nothing to match on.** Publisher XML gives some
    references as plain text, and an answer key made from it holds an empty
    entry for each. Such an entry counted as a missed reference, and the
    extraction of that very reference as a spurious one, so a perfect
    extraction scored below 1.0. A gold reference with no DOI, no title, no
    year with a first author or with volume and first page, and no citation
    string is now set aside: it leaves the recall denominator and the
    per-field denominators, and one unmatched extracted reference per such
    entry leaves the precision denominator. `ref_matching_f1` is null when
    every gold reference is of that kind. The per-paper count is
    `ref_field_counts.gold_refs_unmatchable`. A gold record may instead carry
    the printed string as `bib[].unstructured`, which is matched.
  - **Reference lists printed without titles.** Many chemistry, physics and
    older biomedical journals print a reference as authors, journal, year,
    volume and page. Such a pair could only match on first author and year,
    and that level read the first word of the printed author string. For
    "J. M. Smith, …" that word is an initial, so a correctly parsed list
    scored 0.0 against an answer key that holds family names. The first
    author is now compared by name words ("J. M. Smith", "Smith, J. M." and
    "John Smith" all match the family name Smith; a later author of the list
    does not), and a new level between the title and the first author matches
    the same year, volume and first page (0.8).

  Two rules got stricter. Two author strings that share only a first initial
  ("R. Example", "R. Sample") no longer count as the same first author. At
  the citation-string level the first author's name must stand in the string
  as a whole word; it was a substring test, which an initial passes in almost
  any text.

  Measured on stored predictions for the 300 papers of the public JATS
  benchmark, where 89 papers have a gold reference with nothing to match on
  (2.0% and 3.9% of the references of its two sets). The answer key scored
  against itself passes 100% of both sets; it passed 96.5% and 93.0%. Papers
  passing all four floors, version 5 to version 7:

  | | behavioural science (200) | other fields (100) |
  |---|---|---|
  | bibr, default path | 94.0% to 97.5% | 88.0% to 96.0% |
  | bibr, `--fast` | 88.5% to 92.0% | 91.0% to 99.0% |
  | GROBID 0.9.1 | 61.5% to 64.0% | 62.0% to 71.0% |

  No paper scored lower and no other field moved. Nearly all of the shift is
  the first change; these papers print titled references. In a uniform
  sample of 168 PubMed Central papers, 13 more papers clear the reference
  floor: 8 have gold references with nothing to match on, and the other 5
  can only have gained from the second change. None scores lower, and papers
  passing all four floors go from 143 to 155. Benchmark scores published
  before this change were made with version 5.

### Fixed

- The paper's DOI is found when it is printed only above the citation block
  that follows the reference list. Older BioMed Central articles print
  "doi:10.1186/…" on a line of its own after the last reference, directly
  above "Cite this article as: …", and nowhere else. bibr read that line as
  the last reference's DOI: the paper had no DOI and its last reference
  carried the paper's. A labelled DOI that the article's citation cue ("Cite
  this article as", "How to cite this article") follows directly, in the same
  sentence or opening the next one, is now the paper's own when its label
  opens the sentence (a DOI that ends a reference entry does not qualify) and
  the citation block prints no DOI itself (that one names the paper, as
  before).
  A DOI the first page labels still outranks it. The step that takes the
  paper's own DOI off its reference entries then clears the last reference.
- A running footer that prints the DOI and then the page number no longer
  costs the paper its DOI. Where the text layer leaves no gap between the two
  ("…00777-2112" on page 12), every such page gave a DOI of its own, and the
  real DOI from the pages that kept the gap was rejected as cut short, so the
  selection abstained (`VAL_DOI_AMBIGUOUS`). Two or more header or footer DOIs
  that extend one printed DOI by digits alone, with ends as close together as
  page numbers, are now rejected as `line_join_overrun`. A single longer DOI
  is left to the cut rule as before.

  Both were found in a uniform sample of PubMed Central papers, where 7 of 163
  papers with a DOI had none extracted. Applied to the stored DOI candidates
  of that run, the two rules give 4 of the 7 their DOI (3 and 1) and change no
  other paper; on the 300 papers of the public JATS benchmark neither rule
  applies, and the DOI stays right in all 300 on both paths. A rerun of the
  four papers confirms it: each has its DOI, and the last reference of the
  three BioMed Central papers no longer carries it. In a second sample of 320
  papers that was not used to write the rules, 6 papers that had no DOI now
  have the DOI of their publisher XML, and no other paper's DOI changed. A
  run of the benchmark with `--fast` before and after changed no DOI.

- An author's ORCID iD is found in most papers that carry one. bibr read it
  only when the model copied it from the front page, and on the public
  benchmark's 36 papers that print ORCID iDs it got almost none (F1 0.03).
  It is now read:
  - from wherever the paper prints it outside the reference list: beside the
    byline, in an author note or footnote, or in an "ORCID" or "Author ORCIDs"
    section at the end, also when the iD is broken over two lines;
  - in a born-digital PDF, from the link behind the ORCID icon next to a
    name. Most publishers print only that icon, so the iD is nowhere in the
    text.

  An iD is taken only when its check digit is right, so a grant or table
  number of the same shape is not one. It goes to the author named beside
  it, by full name, by given name when two authors share a family name, or
  by initials. An iD beside an editor's or a reviewer's name ("Edited by",
  "Reviewed by") is given to no author, no iD is given to two authors, and
  an iD the author already has is kept. This holds for the default route and
  for `--fast`.
- The corresponding author is flagged in more papers, and their e-mail
  address is whole more often. The flag and the address are now also read
  from a correspondence block printed above the title, in a sidebar or after
  the abstract, from a first-page footnote, from a "CONTACT name address"
  line, and from a correspondence statement at the end of the paper. An
  address the line break split ("name@uni.edu." and "mo" on the next line,
  or a soft hyphen inside the host) is joined, and an address that had been
  read cut short is replaced by the whole one. When two authors share a
  family name, the given name decides whose address it is. When the
  address does not resemble any name, the author the byline marks with the
  correspondence star gets it, unless the paper says the star means equal
  contribution.

- A typographic hyphen in a PDF's link target no longer ends up in `href`. Some
  publishers write the target with the hyphen U+2010 where the address has
  "-", so the DOI printed as "10.13020/1f35-rn20" came out as
  "https://doi.org/10.13020/1f35%E2%80%90rn20", which does not resolve, with
  the printed address as `link_text`. A hyphen (U+2010) or non-breaking hyphen
  (U+2011) in a link target, as the character or percent-encoded, is now read
  as "-", and a soft hyphen is dropped. `href` is then the address as printed
  and `link_text` is null, as for any link whose target is what the page
  prints. A dash in a target is kept: an address can mean one.


## [0.9.2] - 2026-11-24

A speed and links release. On a CUDA machine the default local plan gets
faster in three ways: on a card of 32 to 64 GB the vLLM LLM server and the
PaddleOCR-VL server stay up together instead of both restarting every chunk,
bibr prepares the next file while PaddleOCR-VL reads the current one, and
`bibr batch` sends 16 papers at a time to a vLLM server it starts, not 4. On an
RTX 5090 with 120 born-digital papers in chunks of 8, 0.9.1 ran 267 papers an
hour, keeping both servers up gave 606 and the lookahead 715. As one chunk of
120, the three together ran 907 papers an hour. Those runs measured speed, not
accuracy. Output-preserving speed-ups also land across CPU ONNX/GBM inference,
stage overlap, layout resizing, CRF/PDFium/text-layer parsing, native HTML/JATS/DOCX
parsing, Crossref prefetch and `bibr serve`. See Changed.

A PDF's `url` list now finds links it used to miss (addresses printed without a
scheme, DOIs printed without doi.org, and links in captions and footnotes),
repairs addresses the line breaks damaged from the PDF's own link annotations,
and splits two addresses printed with no space between them. Links printed in
table cells join the `url` list, which moves the export to schema 12.5; it only
adds the key `url[].table_id`, but `text_id` can now be null.

`LLM_PROVIDER=anthropic` works with Claude Sonnet 5.5 and Sonnet 5, where every
call failed with a 400.

### Added — export schema 12.5 (additive)

- A link printed in a table cell is in the `url` list. A funder's DOI in a
  funding table, a repository address in a resources table and a trial
  registry number's link were in `table[].contents` only. The entry carries
  the new key `url[].table_id`, the id of its `table[]` row, and `text_id`,
  `start` and `end` are null: a table cell is no `text[]` row. `table_id` is
  omitted for a link in running text, so those entries are unchanged.
  In a PDF the link is read from the cell text and from the PDF's own link
  annotations that lie on the table, which gives the whole address where the
  cell wraps it over two lines.

  The export moves to schema `12.5`. `url[].text_id` was never null before:
  code that joins every `url` entry to a `text` row has to skip, or look up by
  `table_id`, the entries where it is. A consumer that validates with the 12.4
  strict schema needs the 12.5 schema.

### Changed

- Output-preserving speed-ups across the pipeline, inference, PDF/native-input
  parsing, enrichment and `bibr serve`: concurrent CPU ONNX/GBM inference with
  batched and length-sorted ONNX classifiers, an O(N log N) OCR repeat
  check, copy-on-write export sanitising, overlapped parse/post-parse/enrichment
  stages, cached layout resize plans with page-level parallelism, fast CRF
  Viterbi and marginals paths, bulk PDFium text reads with less time under
  `pdfium_lock`, front-page DOI evidence reused from `inspect_pdf`, cached LLM
  schemas, Redis `MGET`/pipelined Crossref prefetch, `bibr serve` job-store and
  upload speed-ups, and read-only HTML/JATS/DOCX native-input parsing.

- Wave 4 runtime and parsing speed-ups:
  - `LAYOUT_TEXT_LAYER_DPI` (default `100`, `null` disables) caps page
    rasterization DPI in text-layer mode when figure image exports and
    consensus OCR are disabled, and PDFium renders directly in RGB
    (`rev_byteorder=True`) without BGR-to-RGB channel swapping.
  - CPU ONNX sessions now enable the CPU memory arena with per-run shrinkage by
    default (`ML_ONNX_CPU_ARENA=true`, `ML_ONNX_CPU_ARENA_SHRINK=true`), and
    `StatementTagger` runs through `create_session()` with automatic CUDA EP,
    `ML_STATEMENT_TAGGER_DEVICE`, GPU OOM batch splitting and CPU fallback.
  - NuExtract `references_parse` tags its dynamic `start_index` trailer as
    `nuextract_role="document"` so the instruction prefix stays byte-identical
    across batches for prefix caching.
  - Added opt-in `PIPELINE_HTML_PARSER=lxml` (default remains `"html5lib"`)
    with a direct `lxml.html` table walker (`no_network=True`).

- `bibr setup` now recognises `uv tool` installs (`uv-receipt.toml`), updating
  the tool with `uv tool install --python <ver> 'bibr[...]'` while preserving
  previously installed extras, and prints a concise `PATH` hint when `bibr` is
  not yet on `PATH` (`uv tool update-shell`, or `uv run` / `uv tool install`
  in a project install). The README, Quickstart and Installation docs now lead
  with `uv tool install --python 3.12 bibr` for CLI use.

- `bibr demo` adds an in-page **Extraction mode** toggle (**Fast** vs. **Full**)
  when an LLM is configured (unless started with `--fast`), switching modes
  atomically without restarting the demo, and shows an upfront first-paper
  notice (and progress-bar note / startup banner line when models are uncached)
  warning that the first paper takes longer due to model downloads and loading.

- Refreshed `uv.lock` across 78 non-major packages to releases at least a week
  old (as of 2026-11-17): `onnxruntime` 1.32.0, `pandas` 3.1.1, `pyarrow`
  26.0.1, `pydantic` 2.14.3, `pydantic-settings` 2.16.3, `pypdfium2` 5.15.2,
  `fastapi` 0.163.1, `starlette` 1.10.0, `mkdocs-material` 9.8.1, `pytest`
  9.2.0, `mypy` 2.4.1 and the rest of the non-major lock. Held back where
  something pins or isolates them: `torch` 2.13.0, `torchvision` 0.28.0,
  `triton` 3.7.1 and `transformers` 5.17.0 (`vllm` 0.32.0 compatibility),
  `onnxruntime-gpu` 1.26.0 (CUDA 12 build), `ruff` 0.15.22, `mlx-audio` /
  `mlx-vlm` 0.x bumps, and major upgrades (`huggingface-hub` 2.x, `google-genai`
  3.x, `openai` 3.x, `python-dateutil` 4.x, `cachetools` 8.x, `multidict` 7.x,
  `pymdown-extensions` 13.x, `watchdog` 7.x, `websockets` 17.x). Updated
  `Dockerfile.serve` to `nvidia/cuda:13.5.0-runtime-ubuntu22.04`.

- When the reference tagger's split of a reference list is accepted, the
  `line_stream` entry of `extraction.diagnostics.reference_yield.attempts`
  has `tagger_final` as its only `reason_flags` entry and an empty `spans`.
  It used to carry the stream's and the cascade's quality flags and the
  stream's spans as well, for a split that could not replace the tagger's;
  bibr no longer builds and scores it. The references are unchanged.

- `bibr batch --llm local` on a vLLM server bibr starts now extracts 16 papers
  at once instead of 4. `PIPELINE_MAX_CONCURRENT_POST_PARSE` defaults to 4,
  which suits a cloud quota, but the vLLM server batches up to 64 requests and
  four papers sent it about 4.5 a second. bibr raises the setting to 16 when it
  points the pipeline at that server, the way it already raises
  `LLM_RATE_LIMIT_RPM`. Measured on an RTX 5090 with 120 PDFs in one chunk and
  both servers kept loaded: 476 s instead of 570 s (907 papers an hour instead
  of 758), all 120 extracted with the same row counts. 48 gave 466 s, and a
  paper's extraction then took up to 93 s, so the default stays at 16. Other
  backends keep 4. Set `PIPELINE_MAX_CONCURRENT_POST_PARSE` yourself to
  override it; `4` gives the old behaviour.

- On a card of 32 to 64 GB the default local plan (`--llm local --ocr paddle`
  in balanced memory mode) keeps the managed vLLM LLM server and the managed
  PaddleOCR-VL server up together for the whole run. In 0.9.1 the default LLM
  share of 0.85, PaddleOCR-VL's share and the 6 GB bibr keeps for its own
  models did not fit on anything under about 80 GB, so the two servers took
  turns and both restarted every chunk, which also left speculative decoding
  off. bibr now plans the largest LLM cap that fits beside PaddleOCR-VL and
  that reserve (0.65 of a 32 GB card, 0.76 of 48 GB), and uses it only where
  the LLM would still start with at least 1 GiB more than its model's minimum
  budget. The 4B student needs about 24.4 GiB free on a 32 GB card for that;
  with less free, on a card of up to 24 GB, in aggressive memory mode or for a
  model with no minimum budget, the servers take turns as before. A
  `LLM_LOCAL_MEM_FRACTION` you set is never replanned; one that fits beside
  PaddleOCR-VL now keeps that server up too. With the LLM server up for the
  run, `LLM_VLLM_SPEC_DECODE=auto` turns MTP on where its budget allows, and
  bibr's paper and section classifiers run on the GPU instead of the CPU. On
  an RTX 5090, 120 born-digital papers took 713 s in chunks of 8 against
  1,616 s with 0.9.1 (606 against 267 papers an hour), and 693 s against 818 s
  as one chunk of 120 (624 against 529), bibr starting both servers itself in
  every run. Those runs measured speed, not accuracy; the plan was not run on
  a real card of 40 to 64 GB. Set `LLM_LOCAL_MEM_FRACTION=0.85` to keep the
  0.9.1 plan.

- With PaddleOCR-VL on the managed vLLM server (`--ocr paddle` on a CUDA
  machine), bibr prepares the next file while the server reads the current
  one. The OCR phase handled one file strictly in series: render the pages
  and find their layout, read the PDF's own text, then wait for OCR, and only
  then start on the next file. The server sat idle while bibr prepared a
  file, and bibr sat idle while the server read it. The next file's render,
  layout and text pass now run during the current file's OCR, so the pages of
  at most two files are in memory instead of one. `--memory aggressive` keeps
  the one-file bound, and an in-process OCR engine and remote OCR behave as
  before. On an RTX 5090, with both servers kept up for the run, 120
  born-digital papers took 605 s in chunks of 8 against 729 s without it (715
  against 592 papers an hour), and 570 s against 693 s as one chunk of 120
  (758 against 624), bibr starting both servers itself in every run. Those
  runs measured speed, not accuracy.

### Fixed

- A PDF's `url` list now holds links it used to miss:
  - a URL printed without a scheme ("osf.io/s6bjp", "github.com/org/repo").
    It is read as a link on a host papers print that way (DOI and short-link
    resolvers, and the repositories data and code are deposited in) or under
    a common top-level domain, and only with a path. A file name
    ("data.csv/raw"), a version number, an email address and a top-level
    domain that is also a word or a file extension (".py", ".md", ".se") are
    left alone;
  - a DOI printed without its doi.org URL in the text ("doi:10.5281/zenodo.1",
    a funder's "10.13039/501100011033"). A reference's own DOI in the
    reference list is not a link, as before;
  - a URL in a figure caption, a table caption or a footnote. These rows are
    made after the body text and were never searched.

  `href` is the full target ("https://osf.io/s6bjp",
  "https://doi.org/10.5281/zenodo.1") and `link_text` the printed form.
- A URL in a PDF's text that the line breaks damaged is repaired from the
  PDF's own link annotations: "creativecom-mons.org/licenses/by/4.0" where a
  hyphen was added at a line end, or an address cut at the end of a line.
  `href` is then the annotation's target and `link_text` the printed form. It
  happens only when exactly one of the PDF's link targets matches, and for a
  cut address only when the sentence goes on to print the rest.
- Two URLs printed with no space between them
  ("…/repo):https://doi.org/10.5281/…") are two `url` entries, in PDF, HTML,
  DOCX and JATS input. They were one entry with both addresses in its `href`.
- `LLM_PROVIDER=anthropic` works with Claude Sonnet 5.5 and Sonnet 5. Every
  call failed with a 400 from the API:
  - Sonnet 5.5 rejects a forced tool call ("tool_choice: type "tool" and
    "any" are not supported for this model."). Calls to it, and to Opus 5.5
    and Fable and Mythos 5.1 and 5.2, which reject it too, now offer the
    answer tool without forcing it. The offline Message Batches adapter does
    the same and asks for the tool call in its system prompt;
  - Sonnet 5 rejects a `temperature` ("`temperature` is deprecated for this
    model."). Calls to it carry none, as for Haiku 5.5 already, and
    `LLM_THINKING_BUDGET` is ignored with a warning. The same now holds for
    Opus 4.7, 4.8 and 5, Fable 5 and 5.2 and Mythos 5.

  Sonnet 5.5 ran 390 papers with this change and no failed call. Sonnet 5 has
  not been run on papers since, and the other models were added from
  Anthropic's documentation without a run.

### Security

- Added transitive floors in `pyproject.toml` and refreshed `uv.lock` for
  `dnspython>=2.9.2` (`CVE-2026-128089` / `GHSA-vvf4-9x63-8xvv`, excessive
  memory and CPU use) and `virtualenv>=21.14.13` (`CVE-2026-115586` /
  `GHSA-cx6f-vjhg-g3cc`, unescaped `--prompt` in the Bash activator).
- Renewed the Linux `setuptools` audit exceptions (`PYSEC-2026-3447`,
  `GHSA-xmj3-9gf7-h52w`) in `ci/vulnerability-exceptions.toml` through
  2026-12-08 after confirming `vllm 0.34.0` still pins `setuptools<81.0.0`.

## [0.9.1] - 2026-11-17

The first 0.9 release; this section lists every change since 0.8.0. 0.9.0 was
tagged but never published: its release run failed tests on macOS and Windows,
which pull request checks do not run. Those failures were in the tests and in the
paths `scripts/switch_model_defaults.py` reports, not in what bibr extracts.

A fast run now needs no GPU, no OCR server and no LLM: with no OCR route chosen
it reads each PDF from its own text layer, and it reads citations, statistics
and the front matter with local rules where a full run asks the LLM. Four
models trained for this release become defaults, all ONNX bundles that need no
`torch`: the v7 reference parser, a geometry line tagger, a text reference
segmenter in the CRF's place, and a statement tagger. Each of the last three
turns off with its setting set to null. The paper classifier is pinned to a new
model whose paper types are right for 0.768 of hand-labelled papers, against
0.442. bibr also reads the paper's printed
citation, runs a candidate model under the setting of the model it would
replace with checks that stop a run on a broken bundle, and moves the export to
schema 12.4, which only adds keys. See Changed for the new defaults.

A long batch no longer grows in memory from paper to paper, and an audit of
the whole code base brings the fixes and speed-ups listed under Changed and Fixed.

A first result needs no setup, no key and no PDF (`bibr chew --sample`), and
`bibr chew` prints a mode line, its stages and one summary line; bibr's own log
needs `-v` now, and `-vv` is debug. `bibr setup` recommends only plans that can
start on the machine and says when a check failed, the web demo explains its
errors on the page, and the onboarding docs are rewritten. `bibr serve` runs on
FastAPI and uvicorn instead of LitServe. The Google and Anthropic SDKs and the
serve stack become extras (`google`, `anthropic`, `serve`): a Gemini or Claude
run on a core install stops and names the extra to install. Input checks no
longer need the system libmagic, two models load from pickle-free bundles, and
fixes from a security review stop crafted documents from tying up a run (see
Security).

### Added

A fast run, which makes no LLM call, now reads citations, statistics and the
front matter with local rules where a full run asks the LLM. Each has a setting
that is off by default and that fast mode turns on, so a full run, and a
`--no-llm` run, read them as before.

- `CITATION_RULE_TIER3` links the author-year citations that the exact reading
  of the names leaves over, in place of the LLM question. It reads a family
  printed with other spaces or hyphens, or as the opening words of a listed name
  (never as the first letters of a longer one), a name of six letters or more
  misspelt when one reference of that year fits, "et al." in the ways papers
  write it, and an organisation cited by its initials. A work listed twice
  counts once. A link from a looser reading keeps the `author-year` tier and
  records its reading and a lower confidence in the citation receipt.
- `EQUATION_REPAIR_GLITCHES` reads statistics through the damage a PDF's text
  layer does to them: math italic letters, a box in place of a space, a Cyrillic
  "р" for "p", a "5" or a comma printed where "=" or "<" belongs, and a dropped
  "=". A p-value whose power of ten was not read is left out instead of reading
  its coefficient. The exported expression is located where it is printed.
- `FRONT_TAGGER_RULES` puts right what the front-matter tagger leaves wrong:
  a keyword cut off before its closing bracket, a publisher's name read as an
  author, a letter key printed against a name read as part of it, and the
  affiliations it printed but no author carries or left untagged where no
  author has one, which the export lists as affiliations with no author.
- `FRONT_TAGGER_RULES` also reads back the parts of a byline the tagger left
  out when they are in print: the rest of a name it found one part of ("Marise
  Ph. Born", "Kevin le Roux", "Myeong‑Ha Hwang"), a whole name it skipped in a
  list, and a list of names right under the title that it read as page
  furniture, when it tagged no author at all. Titles such as "Dr." and a trailing
  "and" or mark come off a name part, and a family name tagged in two parts is
  joined.
- `FRONT_TAGGER_RULES` also keeps an abstract whole when an email, a date, a
  volume, an affiliation or a licence line is set into its column. A title, an
  author, keywords or a printed abstract heading still end it.
- `FRONT_TAGGER_RULES` also reads the paper's `language` from its title (a PDF
  declares none). The title's function words or letters decide it; a title they
  do not decide leaves it empty, and an input that declares a language keeps it.
- `FUNDING_RULES` reads `funding` (each funder and the award numbers printed for
  it) from the funding statement, where a fast run left it empty. A funder is a
  run of capitalised words that names an organisation, an acronym, or a name
  with its grant number after it; an award goes to the funder right after it
  when only "from", "by" or "of" stands between them, and otherwise to the
  nearest one before it. An acronym and its expansion are one funder. Author
  initials and names, places, years and call identifiers are not read, and a
  statement saying no funding was received gives none. An input that declares
  its funders (JATS) keeps them. Against an LLM's reading
  of 150 statements the rules were not tuned on, they found nine in ten of its
  funders, and the award numbers matched with an F1 of 0.83; they also name
  funders the LLM missed, and some that are not funders (a programme, an
  affiliation). The
  field's `extraction.fields` source is `rules`.
- `AFFILIATION_RULES` fills the `city` and `country` of each `affiliation` row,
  which a fast run left empty. The string is cut at its commas; the country is
  the last part when it names one ("USA", "Deutschland", "Cambridge MA USA"),
  streets, boxes, postcodes and state codes are dropped, and the city is the
  first place after the university, or without one the last place, never a
  region after it ("Muncie, Indiana"). No country is inferred from a city.
  Against an LLM's parse of affiliation strings the rules were not tuned on,
  the country agreed in more than nine in ten rows and the city in about three
  in four; the institution and department agreed less often, so they stay
  empty for the LLM.
- `python -m bibr.export.compare RUN_A RUN_B` compares two folders of exports by
  content and counts what differs per place in the schema. It leaves out the run
  stamps (`extraction.completed_at`, `timings`, `producer`), treats numbers
  closer than 0.0001 as equal, and exits 1 when anything else differs. Fast
  runs of one build on the text-layer route gave the same content for 60 papers
  on two machines, so there the comparison works as a regression check. See
  "Comparing two runs" in the batch guide.
- The `LLM_SKIPPED` message now names only what the run left undone: author
  roles, and the funders and affiliation parts the rules did not read.

A fast run leaves `metadata.issue` and `metadata.publisher` empty on an input it
reads with the front-matter tagger: checked against the Crossref record of papers
with a DOI, fewer than nine in ten of those readings were right. An input that
declares them (JATS, HTML, ePub) keeps them, and `metadata_match` still reports
what the registry holds. A full run is unchanged.

The evaluator reports `authors_exact_f1`, a diagnostic that counts an author
only when the words of the name equal the gold's, in any order and after
lowercasing and removing diacritics and punctuation. `authors_fullname_f1` is
fuzzy and scores a name with an affiliation letter glued on, or with an extra
word, as right. Neither the gate nor `metrics_version` changes.
- `bibr chew --sample` processes the synthetic sample paper that ships with
  bibr, so a first run needs no PDF: `bibr chew --sample -o sample.json`.
- `bibr inspect` lists every validation finding (what it concerns, the message
  and its code, errors first) and has a "Processing notes" section with the
  entries of `extraction.warnings`. A directory given to it is refused in one
  line.
- `-v` shows bibr's INFO log (stage decisions, model loads, fallbacks) and
  `-vv` adds debug detail, on `bibr chew`, `bibr batch` and `bibr mcp`.
- `-o`, `--out` and `--output` are all accepted by `bibr chew`, `bibr batch`,
  `bibr tables`, `bibr references` and `bibr ref-model download`.
- `bibr setup --global` saves to `~/.bibr/.env`, which bibr reads from every
  folder, instead of `./.env`.
- `bibr.InputFileNotFoundError` (an `InputValidationError` and a
  `FileNotFoundError`, `error_code="file_not_found"`) for a missing input,
  `bibr.InvalidOptionError` (a `ConfigurationError` and a `ValueError`) for a
  bad `ocr`, `refs`, `mode`, `ref_seg` or `consolidate` value, with a "did you
  mean", and `NoExportsError` from `write_tables` / `write_references` with
  the new `require_exports=True`. `BibrError`, `ProcessingError`,
  `InputValidationError` and the other types a caller catches are importable
  from `bibr`.
- `Records` (`result.references` and the other tables) has a one-line `repr`
  and renders as a table in Jupyter.
- `bibr serve` prints one line with its URL, its API docs and its health
  endpoint once the pipeline is ready, and `GET /` answers with the paths it
  serves.
- The web demo has a one-click sample paper, downloads for BibTeX, RIS, the
  data tables (Parquet) and the paper's tables (CSV) beside the JSON, and
  "Notes on this extraction" in plain words.
- Documentation pages: What you get (a tour of the output), Troubleshooting
  and FAQ, R and Metacheck, Web demo, Windows and GPU setups, What leaves your
  machine, and Local model runtime. The CLI reference opens with a
  task-to-command table and groups the `chew` and `batch` options; the settings
  reference opens with what an unconfigured install does.
- The geometry reference segmenter and the front-role classifier read a
  pickle-free bundle format, `bibr-gbm/1`: a JSON manifest (`geom_segmenter.json`,
  `front_role.json`) and the trees as arrays in an `.npz` file beside it, read
  with numpy alone and checked against the SHA-256 the manifest records
  (`bibr/utils/gbm_bundle.py`). The reader reproduces scikit-learn's arithmetic,
  so the probabilities are the same floats the joblib bundles give.
  `scripts/export_gbm_bundle.py` converts a joblib bundle and checks the result
  against scikit-learn before it finishes.
- `REF_GEOM_SEG_MODEL_ID` and `ML_FRONT_ROLE_MODEL_ID` take a local `.json`
  manifest or the directory holding it.

### Added — the paper's printed citation

Many papers print on their first page how to cite them ("Citation: ...", "To
cite this article: ...", "How to cite this paper: ...", or "Full citation:"
with the citation on the next row). bibr used that line only for the paper's
DOI; it now also reads the rest of it.

- The line is found on page 1 (a cover page included), from a label at the
  start of a row to its DOI or link, within its paragraph and at most four
  rows; a label alone on its row takes the next row. The labels are the ones
  bibr already knew, French, Spanish, Portuguese, Italian, German, Russian and
  Ukrainian ones included. It is parsed with the reference parser that parsed
  the reference list, through the same steps as an entry of the list: no other
  model and no network.
- The identity stage, once it has chosen the paper's DOI, decides whether the
  line is about this paper: the DOI it prints must be the paper's; without a
  DOI on both sides, its title must match the extracted title closely; without
  either, its first author's family name must be one of the extracted
  authors'; with nothing to compare, only a label that names this article
  ("To cite this article:", "How to cite this ...", "Full citation:") is
  enough, a bare "Citation:" is not.
- A line about this paper fills what the extraction left empty: the journal,
  volume, issue, first and last page and the publication year, and the title
  and the authors only when the extraction found none. It never replaces a
  value. The volume, issue and pages are taken only when the line agrees with
  every one of them the extraction already has; the authors only from a list
  with no "et al." whose every name can be read. A front matter the extraction
  abstained on (several papers in one file) takes nothing.
- A title or author list read this way adds a `SELF_CITATION_FILLED` warning
  that names the fields and text rows, and its `extraction.fields` record has
  source `self_citation` and rule `self_citation_fill`. A fast run can now
  export an `issue` this way.
- `extraction.diagnostics.self_citation` records the line's text rows, the
  label's strength, the check that decided, whether it was accepted, the
  fields it filled, and, for the title, first author, DOI, year and volume
  where both sides have one, whether the line and the extraction agree.
- `SELF_CITATION_METADATA` (on by default) turns it off. It runs with the
  local reference parser (`REF_PARSE_STRATEGY=ner`, the default and what a
  fast run uses), not with an LLM parse strategy and not with `--no-llm`.

On two evaluation sets, 48 papers print such a line among their first rows.
Parsed offline with a candidate reference-parser checkpoint (not yet a
pipeline run with the default parser), the line gave the gold title on all 40 lines that carry one and the
gold first author on all 46 that carry authors; on lines without "et al." it
named 149 of 150 gold authors. Where the export already had the field, the
line agreed on the DOI (28 of 28), year (35 of 35), volume (18 of 19), first
page (10 of 10) and journal (31 of 31, an abbreviated name counted as the same
journal), and it had a value where the export was empty for the first page in
31 papers, the volume in 22, the year in 11 and the journal in 11.

### Added — running a candidate model

A model setting pointed at anything other than its shipped default is an
override, for comparing a retrained model with the shipped one. A mirror, an
offline copy or a pinned or `main` revision of a shipped model is an override
too: it is recorded as one, and it loads and runs as before.

- Who is affected: only a run whose model setting names a model that cannot
  be loaded, for any reason: a missing path; a Hub repo, revision or file that
  is not there; a Hub that cannot be reached for files that are not in the
  local cache; an unreadable or wrong-kind file, or one that does not run on a
  sample input; a missing `torch` extra. That run now stops with an error
  naming the setting and the reason instead of going on without the model:
  `bibr chew` exits 1, and `bibr batch` exits non-zero with `run_info.json`
  `reason` `model_override_failed`, marks the running papers
  `model_override_failed` (retried on resume) and records none of them as
  failed. `bibr serve` answers such a request `500` with `error_code`
  `model_override_failed`, and `bibr batch --serve-url` stops on it. The same
  failures of a shipped default behave as before.
- An overridden model that loads but raises on a paper sends that paper down
  the tier's error path, which is not always what a run without the override
  would do, and the paper's export carries a
  `MODEL_OVERRIDE_INFERENCE_FAILED` warning naming the setting. When the same
  model raises on three papers in a row on which it ran, the run stops as
  above (`bibr serve` keeps that count across requests for the life of the
  process; a paper the model runs on without an error ends it). A resumed
  `bibr batch` runs the papers written with that warning again, without
  `--retry-failed`, so they get the repaired model's answer (a paper that keeps
  falling back waits for `--retry-failed` after three runs); the run's summary
  names them with the re-runs each has left, and `run_info.json` lists them
  under `override_fallbacks`. A paper that has fallen back three times in a
  row is named as skipped, with the advice to rerun with `--retry-failed`
  after fixing the model, and a run that processed nothing because of that
  exits non-zero.
- The `bibr batch` summary counts the papers a model override stopped as `not
  finished`, says that the run stopped on a model override and that a resume
  processes them, and no longer counts them as failed; `bibr batch report`
  gives the counts as `papers.stopped_on_model_override` and
  `papers.fell_back_on_model_override`.
- `bibr chew` and `bibr batch` load every override the run will use, from a
  local path or the Hub, before the first paper, for every kind of input
  (`--dry-run` too). A setting for a model the run does not ask (under
  `--no-llm`, the section and paper classifiers and the reference models; the
  geometry models without `--ref-seg geom`) is neither checked nor loaded: the
  run warns once at the start, naming the setting and why, and records it as
  `not used in this run`. A `--no-llm` run no longer starts the section and
  paper classifiers, which it never asks. Every overridden ONNX model (the
  reference parser, the text segmenter, the geometry tagger, the front-matter
  tagger, the section and paper classifiers, the statement tagger) runs when
  it loads, at the
  preflight and in the run, on inputs built as a paper's are, in the shapes
  the run sends it: the longest window and a short one, and a batch of
  several and a batch of one for the models that take a batch. Its output
  shape is checked against the labels or tags of its manifest, so a graph
  that opens but would fail on papers, an export fixed to one batch size or
  one length included, stops the run before the first one. A shipped
  default is not probed. The section and paper classifiers loaded outside the
  pipeline's classifier resources (calling the classification functions of
  the library directly) stop on such a failure too, instead of going on with
  the LLM. A local torch directory for a classifier (`config.json` and its
  weights) passes this check on an install with `torch`. `bibr serve` checks
  the files of its local-path overrides at startup.
- `bibr batch` writes one record per override to `run_info.json` under
  `model_overrides`: `loaded` with the sha256 of every file read, or not
  loaded and why.
- A local ONNX bundle may now hold its files in the named directory itself,
  not only in an `onnx/` subdirectory.
- `REF_GEOM_TAGGER_MODEL_ID` (a default since this release, see Changed; a directory or a Hub id with
  `REF_GEOM_TAGGER_REVISION`) adds a geometry line tagger that the `geom`
  segmentation tier asks first. An answer it takes is final; when it declines
  or fails on a paper, the shipped geometry segmenter runs exactly as without
  it, so a decline has no effect on the references. The attempt is still
  listed in the reference diagnostics (`reference_yield.attempts`).
- `REF_TEXT_SEG_MODEL_ID` (a default since this release, see Changed; a directory or a Hub id with
  `REF_TEXT_SEG_REVISION`) replaces the CRF reference segmenter, the last
  resort of every segmentation strategy, with an ONNX token tagger that needs
  no `torch`. The CRF is then not loaded; setting both is an error. Its
  answer goes through the same receipt as the CRF's, and the receipt lists it
  as `text_tagger`. For a list found by its heading it always answers: a list
  in which it finds no reference start comes back as one reference, flagged
  `no_reference_start` in the receipt and with a new `REF_SEG_NOT_SPLIT`
  warning, and does not go on to the marker split. A list that was only
  guessed from the layout (`REF_SECTION_INFERRED`) and holds no reference
  start is declined instead, so a section that is not a reference list is not
  exported as one reference and the citations in the notes can stand in.
- `ML_STATEMENT_TAGGER_MODEL_ID` (a default since this release, see Changed; a directory or a Hub id
  with `ML_STATEMENT_TAGGER_REVISION`) adds a statement tagger, an ONNX
  classifier over the paper's paragraphs that needs no `torch`. Where it finds
  a funding, competing interests, ethics or data availability statement, that
  field takes its statements instead of the rules', with the source
  `statement_tagger`; a field it finds nothing for, or reads exactly as the
  rules did, keeps the rules' value and source. When the paper has no
  acknowledgments or author contributions section, the paragraphs it finds
  become one; a section under a printed body heading (a "Discussion") is never
  retyped. Each adds a `STATEMENT_TAGGER` warning. A
  `--no-llm` run does not use it. The runtime (`bibr.statement_tagger.runtime`)
  needs nothing else from bibr: block texts in reading order in, typed
  statements out. It follows the rules of every model override: a bundle that
  does not load stops the run, and an error on a paper keeps the rules'
  statements with a `MODEL_OVERRIDE_INFERENCE_FAILED` warning. The shipped
  tagger that does not load, or raises on a paper, leaves that paper the rules'
  statements, with a warning in the log.
- For maintainers, `scripts/switch_model_defaults.py SETTING=org/name@<commit>`
  moves a default model to a new Hub pin: the defaults in `bibr/config.py`,
  the matching `ARG`s in `Dockerfile.serve`, the default-model table and the
  `blob`, `tree`, `resolve` and `commit` links in the docs. It stops, writing
  nothing, when the old pin is written anywhere else in the tree (the old
  revision or any abbreviation of it of seven or more characters, also inside
  a URL, and the old repo
  id when the repo changes; code, scripts, `.github/`, `evaluation/`, shell,
  TOML, JSON and YAML files and the docs), lists every such place, and lists
  the tests that name it.

A run with every model setting at its default extracts what it did before; its
exports gain the `extraction.settings.models` block, and the text reading joins
more of the URLs and DOIs that a line break split. See "Running a candidate model" in the configuration
guide.

### Added — the text-layer OCR route

A fast run with no OCR route chosen (no `--ocr`, `--ocr-url`, `--ocr-model` or
`--ocr-profile`, and none of `OCR_BACKEND`, `OCR_MODEL` or `OCR_PROFILE` set)
reads each PDF from its own text layer with the new `text-layer` OCR backend,
whatever GPU the machine has, so it starts with no OCR server, no GPU and no
multi-GB download. `bibr chew`, the library, `bibr doctor`, `--dry-run` and the
local demo choose the route by the same rule, and the run summary says
`OCR text-layer`. A route you choose is kept: `--ocr paddle`, a configured OCR
server or a backend written to `.env` still reads scans.

- `--ocr text-layer` (or `OCR_BACKEND=text-layer`) reads born-digital PDFs from
  their embedded text with no OCR model, on any run. Tables are rebuilt from
  glyph positions, display formulas are read as plain text, and private-use
  glyphs are dropped; each says so in a warning (`TEXT_LAYER_TABLE_REBUILT`,
  `TEXT_LAYER_FORMULA_TEXT`, `TEXT_LAYER_PRIVATE_USE_DROPPED`, which also counts
  the glyphs next to a letter or digit). A page with no usable text layer gets a
  `TEXT_LAYER_PAGE_UNUSABLE` warning and its regions `read_as: unread`.
- A PDF with fewer than half of its text regions readable is refused as
  `scan_needs_ocr`. The failure is not retryable now, and its message gives the
  page verdicts and names the routes that read a scan: `--ocr anthropic`, a GPU
  OCR server, or the hosted demo.
- `OCR_FALLBACK_TO_TEXT_LAYER=auto` makes a run whose automatic OCR chain cannot
  start on the machine (no NVIDIA GPU, no llama.cpp, no Apple silicon) read the
  text layer instead of stopping, and marks the export `OCR_BACKEND_UNAVAILABLE`.
  It is off by default.
- `LIMITATIONS.md` lists what the text-layer route reads less well: tables,
  formulas, private-use glyphs and scans.
- The configuration guide has a section on what leaves the machine: what each
  setup sends and where, the model downloads of a first run, and that a
  Google or `LLM_API_KEY` key in the environment alone makes a plain run a
  full-mode run that sends the paper's text to the LLM provider.
- `bibr serve` follows the same rule, so a CPU-only machine can serve: a fast
  server with none of `OCR_BACKEND`, `OCR_MODEL`, `OCR_PROFILE` and
  `OCR_BASE_URL` set reads each PDF from its text layer and contacts no OCR
  server, and `bibr serve --ocr text-layer` (or `OCR_BACKEND=text-layer`) asks
  for that route in any mode. `/ready` then reports `ocr: not_used (text layer)`
  without probing anything, the start-up log names the route, and a scanned PDF
  is answered with a 422 and `error_code: scan_needs_ocr`, in words for a
  client: the message names the server's `OCR_BASE_URL` setting, not the
  command-line flags. The route belongs to
  the server: a request's `mode` field does not change it. Responses cached on
  this route have their own keys, so a server that shares its Redis cache with
  an OCR deployment never answers with the other's reading.
- `OCR_TEXT_LAYER_READ_OCR_LAYER=true` lets the text-layer route read a scan
  from the OCR text layer the PDF carries (invisible text over an image that
  covers the page, as scanners and publishers add to make a scan searchable)
  instead of refusing it. It is off by default: that layer is somebody else's
  OCR and is often less accurate than an OCR model. A page read this way passes
  the same checks as printed text, and the export names such pages in a
  `TEXT_LAYER_OCR_LAYER_READ` warning. Invisible text on a page with no
  page-sized image stays unread. The refusal of a scan that has such a layer
  now names the setting. On 70 development scans a fast run read 64 with the
  setting and 5 without; `LIMITATIONS.md` has the scores.

### Added — export schema 12.4 (additive)

The export moves to schema `12.4`, which adds the optional keys below; every 12.x
export, 12.3 included, is still valid input for the 12.x reader. A consumer that
validates with the 12.3 strict schema rejects 12.4 exports (the version
constant) and needs the 12.4 schema.

- `extraction.settings.mode` is `fast` or `full`: the run mode that produced
  the export. A `--no-llm` run is `full` with `extraction.llm` null.
- The opt-in `extraction.regions[]` rows carry `read_as` when the text-layer
  OCR backend read the region: `text`, `table_rebuilt`, `formula_plain` or
  `unread`. It is omitted on every other route.
- `extraction.diagnostics.section_classification[]` rows carry
  `header_supplied: true` for a section whose heading the paper does not
  print: `section[].header` is then bibr's own wording ("Abstract" or
  "Introduction" for a section found by its position, the name of a layout
  region, "Acknowledgments" or "Author contributions" for a section the
  statement tagger added). The key is absent for a printed heading, so a list
  of a paper's printed headings can leave these sections out.
- `extraction.diagnostics.self_citation` describes the citation a paper prints
  of itself on its first page: `text_ids`, `cue` (`strong` or `weak`), `check`,
  `accepted`, `filled` and `agreement` (see "the paper's printed citation"
  above). It is omitted when no such line was found. The warning code
  `SELF_CITATION_FILLED` and the `extraction.fields` source `self_citation`
  and rule `self_citation_fill` are new values in open vocabularies.
- `extraction.settings.models` names the models the run was set to load, so
  one export says which models produced it: one row per model with the
  setting that names it, what it does, its Hub repo id and revision (a branch
  or tag resolved to its commit through the local Hub cache), and whether it
  differs from the shipped default. A local model is recorded by a short name
  and the sha256 of each of its files, never by its path. The short name is
  the directory's own name and `@` the first 12 hex digits of a hash over its
  files; a name that is a home directory or the user name, on Windows and
  macOS paths too, is recorded as `local-model`. Each file is hashed once per process, and a model directory
  is listed once, not per paper. The layout model is the one the runtime loads (the ONNX export, or
  the torch checkpoint with `ML_RUNTIME=torch`); the CRF segmenter is listed
  only on an install with `torch`. Rows are per run, not per paper: the
  reference receipts say which segmentation tier ran. `bibr serve` exports
  carry them too.

Both keys are omitted when absent, so an export made outside the pipeline, or
by an earlier version, carries neither.

### Changed

- New default models, all ONNX bundles that need no `torch`, each pinned to a
  Hub commit (the configuration guide's table):
  - The reference parser is v7, `scienceverse/bibr-parser-v7-mmbert-small`
    (mmBERT-small encoder, multilingual training rows), in place of v5.1.
    It ships as an ONNX bundle alone, so it runs on ONNX Runtime under
    `ML_RUNTIME=torch` too, as the front-matter tagger does. Set
    `NER_PARSER_CKPT=scienceverse/bibr-parser-v5-1-ultrabert` with
    `NER_PARSER_REVISION=97b06cc7dd6511bdd53f8855c93a29020231d215` to keep the
    0.8.0 parser.
  - The paper classifier, `scienceverse/bibr-paper-classifier`, is pinned to a
    new model in the same repo (commit `600ef07f`), trained from the previous one
    with paper types from PubMed Central (JATS article types, MEDLINE publication
    types and title rules) while its OECD heads follow the previous model's
    answers. On 362 hand-labelled papers it gets the paper type right for 0.768
    against 0.442, and it now tells meta-analyses, errata and retractions apart
    (recall about 0.9 or more, from near 0). Outside PubMed Central it is weaker
    (0.565 on 92 papers, 0.391 before). OECD L1 agrees with the previous model on
    97% of 10,000 held-out papers. Set
    `ML_PAPER_CLASSIFIER_REVISION=6046171b3198a255acb1f07f81a586a32f399ac4` to
    keep the 0.8.0 classifier.
  - The geometry line tagger, `scienceverse/bibr-ref-line-tagger-v1`, is asked
    first in the `geom` segmentation tier.
  - The text reference segmenter, `scienceverse/bibr-ref-text-segmenter-v1`,
    takes the CRF segmenter's place as the last segmentation tier, so a core
    install has that tier without `torch`. When it cannot be loaded, the CRF
    runs in its place.
  - The statement tagger, `scienceverse/bibr-statement-tagger-v1`, adds its
    statements to the rules'. The acknowledgments and author contributions
    sections it adds carry a heading bibr supplies; the export marks it
    (`header_supplied` in `extraction.diagnostics.section_classification`) but
    does not carry the printed run-in label ("Author Contributions:") instead,
    so heading detection reads about half a point lower on papers that print
    such a statement without a heading of its own.

  On 60 papers on four CPU cores, with bibr's batches of 8, the new models cost
  about 4% more CPU time than 0.8.0's (124 against 119 CPU seconds a paper) and
  raise the batch's peak memory from 8.7 to 10.3 GB; the median stays at 6.5 GB.

  Each of the last three turns off with its setting set to null
  (`REF_GEOM_TAGGER_MODEL_ID=null`, `REF_TEXT_SEG_MODEL_ID=null`,
  `ML_STATEMENT_TAGGER_MODEL_ID=null`). As shipped defaults, none of them
  stops a run when it cannot be loaded: the paper goes on without it and the
  log says so. A setting changed to another model or revision is an override
  and keeps the override rules. `NER_SEG_CKPT` away from its default now needs
  `REF_TEXT_SEG_MODEL_ID=null`.
- Supplementary-material headings have one section type. "Supplementary
  material", "Supplemental material" and "Supporting information" were
  typed `appendix` while "Supplementary materials", "Supplementary
  information" and "Extended data" were typed `endnote`; all of them are
  now `endnote`, and `appendix` is left with appendices. The classifier
  guide states the definition of `endnote`, `appendix` and `footnote`. A
  section under such a heading never holds the reference list, like the
  other `endnote` sections.
- Author-metadata headings are no longer typed `acknowledgment`. A heading
  that says where to write to an author, or that opens author details,
  affiliations, biographies or ORCID iDs ("Correspondence to:",
  "*Corresponding author", "Author details", "About the authors",
  "Affiliations", "ORCID iDs", and their common Russian, Spanish,
  Portuguese, German and French forms) opens a note about the authors and
  is typed `footnote`, with `classification_source` `exact_alias`. The alias
  table had filed "Corresponding author" and "ORCID iDs" under
  acknowledgments, so an address or an ORCID list counted as acknowledgment
  text. The front-matter reader finds these blocks by position and by
  heading and is unchanged. Such a section is exported as a section with its
  rows, not in the `footnote` list, and the statement tagger still gives an
  acknowledgment or an author-contribution statement printed inside it a
  section of its own. "Author note" is left to the classifier.
- The section-type list the LLM reads now gives the same definitions as
  the classifier guide. It had placed conclusions and future work under
  `endnote`, supplementary material under `appendix` and corresponding-author
  and ORCID blocks under `acknowledgment`. Conclusions, outlook and future
  work are `discussion`; a pointer to supplementary material, extended data
  and a publisher's note are `endnote`; notes and author-metadata blocks are
  `footnote`. The type table in the architecture guide says the same.
- In a review or commentary, a methods or results guess on a topical heading
  no longer keeps the body's guessed sections from being typed `discussion`
  (`PIPELINE_NON_IMRAD_BODY_AS_DISCUSSION`). Before, one such guess anywhere
  in the paper ("Accountability" typed results, "5.1 Sensory fields without
  objects" typed methods) switched the rule off, and a retrained section
  classifier, which guesses methods and results more often, switched it off
  on most essays of a 190-paper development set. The rule still leaves a
  paper alone when it prints a methods or results part: a heading typed from
  its own words, a guess on a heading that names the part ("Data and
  methods", "Результаты исследования") or a methods subsection name ("Data",
  "Sample", "Study area", "Empirical strategy"). The cost: an empirical paper
  that the paper-type model calls a review and whose methods and results are
  printed only under topical headings now has those sections typed
  `discussion`. A methods or results guess under the introduction of such a
  paper takes the introduction's type, and a heading that names a framework
  or the literature ("Theoretical framework", "Revisão da literatura") stays
  introduction.
- The section alias table knows the printed introduction, methods, results
  and discussion or conclusion headings of research papers in Russian,
  Ukrainian, Polish, Czech, German, Dutch, French, Spanish, Portuguese,
  Italian, Indonesian, Turkish, Chinese, Japanese, Korean and Arabic, among
  them the longer forms journals print whole ("Материалы и методы
  исследования", "Результаты исследования и их обсуждение", "Resultados e
  discussão", "Fazit für die Praxis"). A part name inside a longer heading is
  trusted only when it covers most of it, so these were left to the
  classifier, which could type them wrongly or below its threshold. Results
  merged with discussion is `results` and conclusions are `discussion`
  ("Заключение", "Simpulan", "Considerações finais"). "Schlüsselwörter" is a
  keywords heading. The same labels printed inside a structured abstract
  ("Métodos", "Material und Methoden", "Conclusão") stay part of the
  abstract when a keywords line, a numbered heading or an introduction closes
  it, as English labels did.
- A fast `bibr serve` with no OCR route chosen no longer waits for an OCR
  server at the default `http://localhost:8080`: it reads the text layer (see
  the text-layer route above) and refuses scans. If you run an OCR server on
  that default address and relied on the default, set
  `OCR_BASE_URL=http://localhost:8080` to keep sending regions to it. Docker
  Compose sets `OCR_BASE_URL` and is unchanged, as is every full-mode server.
- `bibr chew --fast` and `bibr batch --fast` now check, before the first PDF,
  that the front-matter tagger's model can be loaded, and stop with exit code 1
  when it cannot. A fast run reads the title, the authors and the abstract with
  that model alone. Before, a run that could not find or download it went on,
  exported every paper with those three fields empty and a
  `FRONT_TAGGER_UNAVAILABLE` warning, and exited 0. The message says whether
  the model was not found or could not be downloaded. The check resolves the
  model the way the run does, so nothing is downloaded twice, and a model that
  is already downloaded passes offline. A null `ML_FRONT_TAGGER_MODEL_ID` still
  runs without the tagger. Library calls are unchanged. A fast `bibr serve`
  whose tagger model is not on the machine now answers `/ready` with 503 and
  `classifiers: failed_required`, whatever `ML_CLASSIFIERS_REQUIRED` says;
  before, it reported `degraded`, stayed ready and returned papers with
  those fields empty.
- On the CPU, bibr's ONNX models (layout, sentence segmenter, reference parser,
  section and paper classifiers, front-matter tagger) now size each session's
  thread pool to the CPUs the process may run on, and idle workers block
  instead of spin-waiting. onnxruntime sizes each pool from the machine's CPU
  count, ignores a CPU affinity mask and a container CPU quota, and spins its
  idle workers, so a process pinned to four CPUs on a 16-thread machine ran 16
  workers in each of its six sessions. On 20 open-access papers (373 pages)
  in fast mode on four pinned CPUs, the whole pipeline used 1,381 CPU-seconds
  instead of 7,506 (5.4 times less), and all 20 results are identical. In full
  mode with a stubbed LLM and the text-layer route, 10 papers (186 pages) took
  175 s instead of 540 on four pinned CPUs and 123 s instead of 219 on 16, with
  identical results and no clear change in peak memory. `ML_ONNX_THREADS`
  (default `0`, the CPUs the process may use) and `ML_ONNX_SPINNING` (default
  `false`) set either back; see
  [Local model runtime](docs/guides/model-runtime.md#cpu-threads).
- The sentence segmenter batches its texts shortest first, because it pads every
  text in a batch to the longest one. On 24 papers (1,183 texts) on four threads
  this took 345 CPU-seconds instead of 464 and 651 MB instead of 902. In the
  full-mode runs above, the parse stage took about a third less time. A break's
  score moves slightly with its batch, so a break right at the threshold can
  flip: over 534 papers, 5 changed one sentence boundary.
- The layout detector's page resize works on uint8 planes block by block, at 28
  CPU-ms a page instead of 111 on 59 test pages, with identical bytes.
- With LLM section escalation on (the default), the section classifier now
  sends every heading it labels with less than 0.9 probability to the LLM (was
  0.5). `ML_SECTION_CLASSIFIER_MIN_CONFIDENCE` is unset by default: 0.9 while
  `ML_SECTION_CLASSIFIER_LLM_ESCALATION` is on, and 0.5 when it is off, where a
  collapsed heading stays `unknown` and 0.9 lost 1.3 to 2.8 points. A value you
  set applies either way. On 388 open-access PMC papers held out from the
  classifier's training and from the choice of 0.9 (10,074 headings labelled in
  their JATS XML), heading accuracy rises from 0.822 to 0.831 (+0.9 points
  [+0.5, +1.4]), while the headings sent to the LLM rise from 430 to 1,026 and
  the papers with a section LLM call from 232 to 305. On the 119 development
  papers and 86 psychology and social-science papers the threshold was chosen
  on, accuracy rises by 2.4 and 2.9 points. Qwen3.8-27B answered the
  escalations in these runs.
- A paper that prints its abstract in more than one language now gets the
  version printed first, even when a later version is in English. The
  front-matter prompts used to ask for the printed English version; the title,
  the byline and the keywords already kept the version printed first, and the
  abstract now follows the same rule, in the prompts and in the front-matter
  tagger. Re-extracting a paper that prints a non-English abstract before an
  English one changes its `abstract` field.
- A CUDA card that nothing in a run can load onto no longer decides the memory mode.
  The automatic rule put every machine with an NVIDIA card of 8 GB or less in the
  aggressive mode (3 papers a chunk, the layout model unloaded and loaded again
  around each), even when the run started no OCR engine and no LLM server and the
  install had no CUDA onnxruntime and no torch, so the card stayed empty. Such a run
  is now planned as on a machine without a card: balanced unless system RAM is 8 GB
  or less. On 20 papers in fast mode on 12 cores the balanced mode took 295 s against
  337 s, at a peak of 4.4 GB against 4.0 GB, with identical exports. A
  `PIPELINE_MEMORY_MODE` you set and `--memory` are followed as before.
- A fast run that reads the PDF's text layer opens each PDF once. The text-layer read
  used to open the file a second time and repeat the furniture strip and the
  character read that the inspection had just done, about 40% of the native-text
  stage's CPU time (2 to 4% of a fast batch's wall time). Exports are unchanged.
- `bibr serve` renders a JSON result without FastAPI's `jsonable_encoder` copy when
  the result is plain JSON data, which an export is: 11 ms against 81 ms for a
  0.77 MB export, with the same bytes.
- A sealed local sentence-segmenter bundle is hashed once when it is resolved, not
  twice, and an export no longer resolves it again for every paper (about a second
  per paper for the default model's two graphs).
- `bibr chew` serializes a result for stdout only when it prints it there.
- `bibr setup` no longer writes `PIPELINE_MEMORY_MODE`. It shows the memory mode a
  run will get, and bibr chooses the mode for each run as it does without setup (a
  test already held the two to the same answer). A line in `.env` held every later
  run to the answer of the day setup ran: a run with another `--llm` or `--ocr`, on
  a different card, or under a container's memory limit kept a mode that no longer
  fit it. Merging into an existing `.env` comments out the line an earlier setup
  wrote and says so; a value the rule never gives on that machine (`keep_all`, or
  `aggressive` where there is room) is yours and stays. Set `PIPELINE_MEMORY_MODE`
  or pass `--memory` to hold runs to one mode.
- An ONNX run no longer imports torch to place the section and paper classifiers.
  Where torch is installed that import cost about 480 MB of resident memory for a
  model torch never ran; where it is not (the gpu extra alone), the classifiers
  were told there was no card and stayed on the CPU. onnxruntime's CUDA provider
  and nvidia-smi now answer for an ONNX run, and torch for `ML_RUNTIME=torch` or an
  overridden classifier.
- The reference parser no longer waits for the process-wide inference lock when it
  runs on onnxruntime's CPU provider, so the papers of a chunk parse their
  references at the same time. The lock stays for every other provider and for
  torch models, which it was written for. Four threads parsing the references of 20
  papers took 96 s against 164 s on three cores, with identical output.
- A model file missing from the Hub cache under `HF_HUB_OFFLINE` is reported as
  that: a warning naming the repository and revision, where an INFO line said no
  ONNX bundle existed and the torch fallback's unrelated error was the only
  warning; and the first-run notice no longer says it is downloading.
- Removed code nothing called: `citation_matcher.match_year_less`,
  `self_citation.split_printed_authors` (the export's name splitter does its job),
  `research_integrity.copy_integrity_statements`,
  `statement_tagger.pipeline.tagger_confirms_rules`, `merge_split.detect_merges`,
  the classifiers' `from_pretrained` constructors, and the `table_title` and
  `chart_title` caption labels, which the layout model does not emit.
- `bibr chew` and `bibr batch` print their progress, warnings and errors only.
  bibr's INFO log lines (timestamp, logger name, level) used to be printed on
  every run; they now need `-v`, and what `-v` printed before (debug) needs
  `-vv`. Log records shown without `-v` are one plain line with no traceback.
  A managed OCR or LLM server still announces that it is starting.
- A run opens with one line (mode and OCR route) in place of four, and input
  files are checked before it: a mistyped path or an unsupported file is
  reported alone, before any model loads. `--dry-run` prints the plan only.
- The line under each result says how much is worth checking and where, as in
  `2 warnings to review (authors) · 1 processing note · details: bibr inspect
  result.json`, in place of the first two validation codes. `LLM_SKIPPED`,
  which every fast run carries, is not counted.
- A usage error is one line with the nearest real command, option or value
  (`Unknown option '--ouput'. Did you mean '--output'?`) and the help command
  to run, in place of the usage synopsis. `bibr chew --help` groups its
  options under headings and its examples are about `chew`.
- Several papers with no `-o` are written to stdout as JSON Lines, one paper
  per line: indented documents back to back were not readable as JSON. `-o`
  naming a `.json` file for a directory or several inputs is refused instead of
  creating a directory of that name.
- Exports and the files beside them are created with the process umask
  applied; they were owner-only (0600). A paper read from stdin is named
  `stdin` (`paper_id`, `source.file_name`) rather than after a temporary file.
- `--ocr anthropic` (and `OCR_BACKEND=anthropic`) uses `claude-haiku-5-5` when
  `OCR_VISION_MODEL` is not set; it used to send the Gemini default to
  Anthropic. A cloud OCR backend with no API key stops the run before any model
  loads, and `--dry-run` lists it as a blocker.
- A full run with neither an LLM credential nor an OCR runtime reports both,
  the credential first.
- `bibr doctor` reports a missing `.env` and an unconfigured Redis as ok lines:
  a default install ends with no warnings. A failed LLM connection shows the
  provider's message once instead of the raw response body three times.
- `bibr config example` prints every setting commented out, with comments
  wrapped at 88 columns, so the file can be saved as `.env` unchanged. Its
  short form covers the run mode, the provider and its keys, the OCR backend
  and the Crossref address. `.env.example` is that output plus a `bibr serve`
  section.
- `bibr setup`: a plan that cannot start on this machine says so, names what
  is missing and is no longer the default answer; declining the local plan
  leads on to the private-server and cloud questions; `--advanced` offers
  `text-layer` and defaults to an OCR route that can start here; an empty API
  key is refused; the `demo` extra is no longer recommended, `gpu` only where
  the driver supports it, and a large extra is installed only on request, with
  the command shown; an existing `.env` is merged without commenting out
  hand-written values unasked, and overwriting keeps `.env.bak`; the closing
  screen names the file written and the mode, lists any check that failed and
  exits 1 in that case; without a terminal setup says how to configure bibr
  instead and exits 2. The first-run download size is the one `--dry-run`
  computes.
- `bibr batch`: a resume with nothing left says so; interrupted papers are
  counted apart from failed ones (`papers.interrupted` in the report,
  `n_interrupted` in `run_info.json`); the warnings row uses short phrases and
  leaves out `LLM_SKIPPED` (`--json` keeps the codes, with `LLM_SKIPPED` under
  `warnings.expected`); stages under 0.5% of the time are not listed.
- `bibr tables` and `bibr references` skip the `run_info.json` and
  `validation_report.json` a batch run writes without a warning, and exit 1,
  writing nothing, when no export was read; a paper given in place of an
  export is named as one.
- `bibr serve` shuts down on SIGTERM (`kill`, `docker stop`) the way it does on
  Ctrl-C; under LitServe the API and worker processes kept serving.
- The web demo is rearranged around the result: a paper card (title, authors,
  journal, DOI, abstract), five tabs with empty states, a references table
  that wraps, plain wording for modes and stages, and a start-up banner with
  the URL. `bibr demo --log-level` defaults to `warning`.
- On the library path a missing input file, an unsupported format (the message
  names the extension and the formats bibr reads) and an unknown `ocr` backend
  are refused before the pipeline is built, without a logged traceback. The
  scanned-PDF message names `ocr=` arguments there and CLI flags on the command
  line. `import bibr` adds a `NullHandler` to the `bibr` logger, and
  reference-extraction notes are logged at INFO: they are in
  `extraction.warnings`.
- README, the site home, Quickstart and Installation describe what an install
  does today: a first result needs no setup and no key, `bibr setup` is the
  optional step that adds an LLM or OCR, and `--fast` (not `--no-llm`) is the
  way to keep a run local. The tester guide is retired; its content is in the
  Windows and GPU, R, Web demo, Installation and Troubleshooting pages. The
  configuration guide starts with the settings most people touch and a mode
  table, and its runtime internals moved to Local model runtime.
- In a local `bibr batch` on the streaming path (a cloud LLM or a fast run,
  memory mode not `aggressive`), a chunk starts once the chunk before it has
  read its last page, instead of after that chunk's last paper is exported.
  The page reading no longer idles at each chunk boundary while the chunk
  before finishes its last papers (about 10 s per boundary for a fast run of
  8-paper chunks on 8 CPU cores). At most two chunks are in flight, they
  share the limit of two files in the later stages, and verdicts are still
  written chunk by chunk in order. `PIPELINE_OVERLAP_CHUNKS=false` turns it
  off. Ctrl-C now records every chunk in flight as `interrupted`, and a model
  override that stops the run also stops the chunk running beside it, whose
  papers are recorded `model_override_failed` and run again on resume.
- **The Google and Anthropic SDKs are extras, not core dependencies.** `google`
  installs `google-genai` and `jsonref` (`LLM_PROVIDER=google`, the provider a run
  without a `.env` uses, and `OCR_BACKEND=gemini`); `anthropic` installs the
  anthropic SDK below 1.0 (`LLM_PROVIDER=anthropic`, `OCR_BACKEND=anthropic`).
  `batch` now means `bibr[anthropic]`, and `all` includes both. A core install
  keeps LLM extraction through any OpenAI-compatible endpoint, since Instructor
  stays core and brings the openai SDK.
  - **Migration:** `pip install bibr` followed by a Gemini or Claude run now
    stops before any work: `bibr chew`, `bibr.chew()`, `bibr doctor` and
    `--dry-run` name the missing extra and the command that installs it (`pip
    install "bibr[google]"`). `bibr setup` installs the extra for the provider or
    cloud OCR backend you pick. The serve image installs both. A fast run, `--no-llm`
    and the local model servers need neither.
- **`bibr serve` no longer runs on LitServe.** The HTTP API is a FastAPI app
  under uvicorn, and bibr starts and watches its one inference worker itself
  (`bibr/serve/worker.py`). Requests, responses and status codes are unchanged:
  a worker error keeps its status and detail, any other worker failure is a
  generic `500`, a request that waited past `PIPELINE_TIMEOUT` for the worker is
  a `504`, bodies over the cap are a `413`, and responses from 1000 bytes are
  gzipped. LitServe's undocumented `GET /info` route is gone (it answers `404`,
  or `401` without the bearer when auth is on), and `GET /` answers with the
  paths bibr serves in place of LitServe's bare text. Also gone is LitServe's
  `LIT_SERVER_API_KEY` and `LIGHTNING_CERT_PEM` handling, which bibr never
  configured.
- **The serve stack is an extra.** FastAPI, uvicorn and python-multipart move from
  the core dependencies to the new `serve` extra, which `all` includes; litserve
  is no longer installed. `bibr serve` without the extra exits with an install
  hint (`uv tool install 'bibr[serve]'`). The serve image installs it.
- Input validation no longer needs the system libmagic library, so a plain
  `pip install bibr` on macOS or Linux works without installing it first.
  Built-in content checks in `bibr/input/sniff.py` identify PDF, DOCX, JATS
  XML, HTML (including UTF-16) and ePub inputs, and executables, the same way
  on every host; libmagic is no longer consulted even when it is installed.
  `python-magic` and `python-magic-bin` are no longer dependencies, the serve
  image no longer installs `libmagic1`, `bibr doctor` drops its libmagic
  check, and the install docs drop the system prerequisite.
- An HTML or JATS XML file that mentions the PDF header (`%PDF-1.7`) near its
  start is accepted; it was rejected as a mislabelled PDF.
- A file that starts with a DOS or Windows (`MZ`) or Linux (ELF) executable
  header is refused under every extension (`unsupported_format`). With
  libmagic such files reached the format checks, and a PDF placed behind an
  `MZ` header was accepted.
- Error codes only: an ePub whose `mimetype` member is not first, renamed to
  another supported extension, is `unsupported_format` (was
  `corrupted_file`); a truncated DOCX, or a text file that mentions `%PDF-`
  without a version, renamed to another supported extension, is
  `corrupted_file` (was `unsupported_format`).
- `REF_GEOM_SEG_REVISION` and `ML_FRONT_ROLE_REVISION` default to new revisions
  of the two model repos (`88a292ff`, `a1fd6637`) that hold the `bibr-gbm/1`
  files. Their scores are bit-identical to the joblib bundles'.
- scikit-learn and joblib are no longer bibr dependencies, and bibr reads no
  pickles. A `.joblib` bundle named by either setting is refused with how to
  convert it (`scripts/export_gbm_bundle.py`, which needs the dev group).
  `bibr doctor` no longer checks for scikit-learn.
- The text-layer route reads a scan's own OCR layer (invisible text over a
  page-sized image) in place of refusing the file as `scan_needs_ocr`, when the
  scans are the only reason for the refusal and most of the layer's words are
  known words. A `TEXT_LAYER_OCR_LAYER_READ` warning names the pages.
  `OCR_TEXT_LAYER_READ_OCR_LAYER` is now unset by default; `true` still reads the
  layer of every scanned page, and `false` never reads it and refuses the file as
  before.

### Fixed

- A fast run reads a byline that prints one author per line, or breaks a name
  across lines, as the printed authors. The front-matter tagger's rules saw the
  byline with its line breaks turned into spaces, so they ran two authors'
  names together, cut a name short or filed its last word under the next
  line's affiliation. They now read each word's line from the region's text: a
  line that prints one whole name is one author, and the last author on a line
  takes the name words left on it.
- A fast run no longer leaves the title, authors and abstract empty when the
  tagger reads the paper's title from a translation printed in a later block
  without a byline. When that title is in another language than the bylined
  record's abstract, the bylined record is selected and its own printed title
  is exported. Same-language blocks, such as an abstract book's, still leave
  the front matter empty.
- A reference's article number with a year suffix, such as "e00376-18" in
  ASM journals, is kept whole as the first page. The reference parsers and
  the page-range backfill split it at the hyphen into first page "e00376"
  and last page "18". A letter-prefixed first part followed by a shorter
  bare number is an article number when the number, completed with the
  leading digits of the first part, would not be larger ("00318" is below
  "00376"); otherwise it is an abbreviated range ("S163-9"), which keeps its
  printed last page as before.
- The heading repair that restores spaces in a glued alias ("KeyWords" to
  "Key Words") no longer keys aliases written without ASCII letters. Every
  Cyrillic, CJK and Arabic alias had the same empty key, so the last one in
  the table was offered for any heading in those scripts; that alias has no
  space today, so no heading changed, but a spaced alias added after it
  would have replaced such headings.
- A reference whose DOI is printed only as a resolver link no longer loses the
  DOI when the parser files the link under `url`. This happened when the
  printed link was broken by a line wrap (`https://doi. org/10.…`) or misprinted
  without `org/`. The DOI is now read from a `url` value that is, as a whole, a
  resolver link; a DOI the parser emitted is never replaced.
- A DOI or URL printed across a line break is joined again in more of the shapes
  a PDF's text layer produces, and a line that is not part of it is no longer
  glued on. A line that ends on "10." before the rest of the DOI, right after the
  registrant slash, or inside a word of the suffix no longer leaves a space inside
  the DOI, which cost the link the DOI makes. A long URL whose scheme lies far back
  on the line is joined as a short one is, and a wrap after "/", "_", "=" or "&",
  inside a word of the path or before a file extension is read as part of the path.
  A dot that ends a DOI no longer pulls a following link or reference into it. A
  hyphen at a line end printed as U+2010 or U+2011 is joined or kept by the rule an
  ASCII hyphen follows.
  - A wrap inside a link joins only when the first word of the next line is made
    like the rest of it: it holds a path or query character, a file name, an
    identifier (a run of digits among letters, a long mix of letters and digits,
    several colons or dots), a hyphenated slug of three words or more, the end of a
    word the wrap split, or it stands alone, that is, ends its line, is followed by
    a citation ("accessed 2024") or by no word of prose. Prose ("results show",
    "well-being"), a code ("COVID-19", "H1N1"), a name and its initials, a label
    ("ISSN", "E-ISSN", "DOI:", "e-mail:"), a bracketed date or note, a new link or
    DOI and the number of the next reference stay on their own line. This holds for
    a link of any length: some wraps that the earlier releases joined after a
    trailing "/", such as "/" before "(accessed on 3 March 2020)", "[Last accessed
    ...]" or "2016 Volume 4", are now left as printed.
  - A no-break or thin space ends a word of the text, as a space does, when the wrap
    is read, and a host that a wrap splits at its dot is joined inside a link that
    holds another address ("web/2012/http://www." and "communities.example.gov").
  - The shapes that rejoin the suffix of a DOI after a closing bracket, an
    underscore or a dot, and inside a word, run on reference entries and on text of
    unknown kind. `fix_ocr_artifacts` takes `reference` (default `None`, unknown); the
    PDF parser passes `False` for every region whose layout label is not a
    reference, and the reference line stream passes `True`. In a replay over the
    stored text of about 4,000 papers none of these shapes fired outside reference
    entries, so they are not applied there. The other shapes run on every region.
  - The work per link is bounded: the text before a wrap is read back to the last
    space but at most 1,000 characters, and the text is scanned in one pass (at most
    three when a pass changed something), so a link printed over thousands of short
    lines is joined in time that grows with the number of lines. A link that holds a
    word of more than 1,000 characters without a space is left as printed.
  - Text without a DOI, a URL or such a hyphen at a line break comes out as before.
- A region the cloud vision OCR (`--ocr anthropic`, `openai`, `gemini`) could not
  read after its retries, or whose answer was cut off at its output cap, now
  shows in the export as an `OCR_REGION_FAILED` warning with the page, the
  region and the reason. Before, the region was exported blank and only the log
  said so, so a paper could lose paragraphs behind a clean export and exit
  code 0. The file still goes on, a key with no quota left still fails it after
  five such regions in a row, and a region the model reads as empty is not a
  failure.
- An affiliation list printed at the end of the article under its own heading
  ("Author details" in BMC journals, "Affiliations" in Springer's, also "Author
  information" and "Author affiliations") is now read whatever section type the
  heading was given.
  In fast mode that section is typed `unknown`, so the list was skipped: authors
  whose affiliation is defined only there were exported without one, or with the
  corresponding author's.
- Fast mode now links an affiliation to its authors by the key printed in front
  of it ("a Department of ...", "1. Department of ...") and after the author's name
  ("Tan a,b,d") when the front-matter tagger read the names and the affiliations and
  left the keys untagged. Such affiliations were exported with no author. A key is
  read only directly in front of an affiliation, where it opens the line or follows
  a name, a mark or another affiliation, and in the run of keys after a name; on a
  paper where the tagger marked no key at all, only when every author carries one.
- A fault inside bibr while it reads one layout region from the PDF text layer now
  leaves that region empty and reports it (`TEXT_LAYER_READ_ERROR`, with the page and
  the kind of region); the rest of the paper is read. Before, the whole paper lost its
  text layer and stopped with `scan_needs_ocr`, which told the user to run OCR on a
  PDF that had a good text layer.
- On Linux, the memory mode and the batch size chosen from it now follow a cgroup
  memory limit when it is smaller than the machine's RAM. In a container or a batch
  job given 8 GB on a larger host, bibr read the host's RAM, chose `balanced` and
  could be killed for memory; it now chooses `aggressive`, as on an 8 GB machine.
  `bibr setup` reports the same figure. That is not yet enough for a long fast-mode
  batch with no swap: under an 8 GB limit with swap off, runs of 60 papers stopped for
  memory after 33 to 51 of them, with 0.8.0's models as well as this release's,
  because the batch's memory rose from paper to paper. The cause was onnxruntime's
  CPU memory arenas, which the arena entry below ends.
- Choosing fast mode when `bibr setup` merges into an existing `.env` now comments
  out an `OCR_BACKEND`, `OCR_MODEL` or `OCR_PROFILE` left by an earlier setup, and
  says so. Fast mode reads the PDF's text layer and setup says document contents
  stay on the machine, but an `OCR_BACKEND=anthropic` written by the cloud plan
  still sent page images to Anthropic. A fast setup that picks an OCR route keeps it.
- A fast run no longer empties a paper's title, authors and abstract because its
  first pages print a second title, such as a translation, a journal masthead or a
  running head. Abstaining protects a model that reads only the selected block, and
  the tagger has read the page by then, so the block printing the tagger's title is
  selected. Two blocks that each print a byline can be two papers, so they still
  abstain, as does a tagger answer with no title or no author, a title no block
  prints, or a title in a block that is no record. So does a title in a block
  without a byline while another block prints one, and a tagger author whose
  family name the selected block doesn't print, since both can mean the tagger
  joined two papers. A full run, and a run given an expected identity, abstain as
  before.
- A byline printed under a title no longer ends up in the title when the names are
  written in Han, kana or Hangul with no space inside them. The check that a row
  names an author looked for separate words of more than two letters, so it missed
  such names and took the row for a subtitle. It now also looks for the whole name
  in the row. One character of a name does not count, and a two-character name
  counts only where no other Han, kana or Hangul touches it, so a real subtitle
  still folds.
- Under the front-matter rules, an affiliation key glued to a family name now comes
  off when the paper shows the letter is a key, also where the model tagged none of
  them: "Tessb" reads "Tess". The letters count when they run in order through the
  affiliation block, lone or glued to a word in any script ("bÉcole"), when a line
  opens with one after a footnote symbol, or, for a capital, when the byline prints
  it alone. A symbol after the name no longer hides the key, a key printed apart
  ("Silva a", "Silva ᵇ", or a letter in marks after a space, "Silva *,b") keeps the
  name's last letter, and a lower letter leaves a run only if
  the byline has not shown it yet, so "Moreirab" after a name keyed "a" keeps its
  "a". An all-capitals name still keeps a final "I". A key taken this way that the
  tagged affiliations do not hold reports `affiliation_mark_unresolved`, as any such
  key does. A mark glued to an affiliation's first word ("aUniversità") keys it with
  the letter, and a loose email goes to the longer of two family names it holds.
  These apply with `FRONT_TAGGER_RULES`, which fast mode turns on.
- On the text-layer route, one glyph with no character mapping no longer empties
  its whole region. Such a glyph reads as a control character, and any control
  character made the region unusable, which suited a route where OCR reads it next
  but here left abstracts blank. A region with one, or at most one per 100
  characters, is now read with U+FFFD in place of each, and a
  `TEXT_LAYER_GLYPHS_UNMAPPED` warning counts them. The mark stays because what the
  glyph stood for cannot be recovered and leaving it out can change the meaning
  (a superscript minus in "W m-1"). More of them, and any in a display formula,
  still reject the region. A region with U+FFFD rates 0 in
  `extraction.diagnostics.text_quality`, so many of them can lower that score and
  raise `LOW_TEXT_QUALITY`.
- Tables rebuilt from the text layer keep a cell whose text wraps in its row:
  a line set closer under the text above it than the table's rows sit to each
  other continues that cell, and a word broken at the line end is joined again.
  Before, every printed line became a row. A line of numbers always starts a
  row, and in a table set solid, where every line sits that close, each line
  stays a row. A table printed turned a quarter is read upright, a comma or full
  stop no longer makes a row of its own, and gaps along a line are measured for
  the page's shape, so a Letter or landscape page splits words and columns as an
  A4 page does. A table region gets the text checks other regions get: private-
  use glyphs are dropped and counted, a glyph with no character mapping shows as
  U+FFFD and is counted in `TEXT_LAYER_GLYPHS_UNMAPPED` (in a table however many
  there are, since a math font can map none of its brackets), and a region of
  broken text is left unread.
- Text drawn with alpha 0 over its own printed outlines is no longer dropped as
  hidden text. PDFs written by Chromium draw fake bold as vector outlines and lay
  transparent text over them to keep it selectable, so on preprint cover pages
  the title, the author names and the labels disappeared. The ink under the text
  has to have the shape of its glyphs: transparent text over an empty part of the
  page, a band, a rule, other outlines or visible text still counts as hidden.
  The check can be fooled by single letters under about 9 pt over a band, or by a
  filled box the size of each letter.
- On a Mac, `bibr chew` no longer fails every PDF with `Layout analysis failed`
  unless you pass `--device cpu` (#257). ONNX Runtime's CoreML provider came
  before the CPU in the default chain, and the layout model fails on every
  CoreML configuration. The local ONNX models now run on the CPU provider by
  default. Setting a model's own device to `mps` still opts in to CoreML, except
  for layout, which stays on the CPU provider.
- A long author list no longer loses all but its last author when it wraps right
  after its "&" or "and" (#217). The geometry segmenter could take the last
  author's line, which reads like a one-author entry, for the start of a
  reference, and that entry then took the date, title and DOI. A line after one
  ending in "&" or "and" no longer opens an entry, in the geometry segmenter and
  in the reference line stream.
- A reference whose first surname has a non-ASCII letter ("Novák,", "Šimić,") is
  now read as opening an entry even when its first line holds no year. The
  geometry model's `starts_author_date` feature only knew ASCII surnames, so such
  a line was glued to the entry before it. The model is not retrained, and every
  ASCII line keeps the value it was trained on. On 330 PDFs with reference lines
  the two fixes change 23 line labels, all of which read as correct by hand, and
  the model's boundary F1 on 86 gold papers stays at 0.996.
- A hyphenated initial broken at a line end ("Falk, L.-" / "S.") no longer keeps
  the line break's space in `authors` ("L.- S."), which is now "L.-S.".
- Text too small to read no longer reaches the text layer, where an LLM would
  read it. Visible text under 3 pt, measured through the text, page and form
  matrices, whatever its rotation, and hairline letters squeezed to a sliver
  now count as hidden (rule `hidden_text/3`); the limit was 1 pt, and rotation
  could escape it. A short exponent or subscript printed in ink beside readable
  small print stays; one in white or at alpha 0, or beside small print that is
  hidden itself, goes. Small plot and diagram labels leave the text layer too, as do some
  table cells shrunk below 3 pt. PDFs that insert hairline letters into words
  ("lalin" printed as "lain") now read correctly. The new rule version changes
  the OCR cache key, so cached papers are read again.
- Text painted over by a later rectangle, image or form, text too pale to read and
  text at a near-zero fill alpha no longer reach the text layer (rule
  `hidden_text/4`). The page is rendered without such an object, and the object
  goes only when nothing changes. Grey of about 0.88 and paler goes under 14 pt;
  darker grey stays, and so does larger pale text. Words the page still prints, as
  outlines or a picture of them, stay, and so does a scan's OCR layer under its
  images. Replaced running heads and corrected values now read as printed. Across a
  large mixed corpus the removed text is 0.005% of the characters, in about 4% of
  the PDFs. Rendering adds about 3.5 ms per page.
- Text a clip hides no longer reaches the text layer (also rule `hidden_text/4`). A
  figure cropped from a whole page used to bring that page's text along, so pages
  read twice. An object goes when its box lies outside its clip, or its clip is not
  one rectangle, and it draws no ink rendered alone. A few labels of figures printed
  as pictures go with such copies, because the copy was their only text.
- A long batch no longer grows in memory from paper to paper. The growth came from
  onnxruntime's CPU memory arenas: each model's session kept its largest allocation
  for the rest of the run. glibc's per-thread malloc arenas added to it. bibr's CPU
  sessions now run without an arena (`ML_ONNX_CPU_ARENA=true` restores it), and a
  batch limits glibc to two malloc arenas before it starts (`PIPELINE_MALLOC_ARENAS`,
  default `2`; Linux with glibc only; a `MALLOC_ARENA_MAX` in the environment wins).
  A fast batch of 60 papers under an 8 GB limit with swap off, which bibr could not
  finish before this fix (it stopped after 33 to 51 papers), now runs to the end at a
  peak of 4.7 GB. The memory it keeps between papers stays at 1.6 to 2.0 GB instead of
  climbing from 3.4 to 5.3 GB. Without a memory limit, the peak of the same batch
  fell from 7.8–9.5 GB to 4.2–4.8 GB, at about 1% more CPU time and 2–3% more wall
  time per paper (two runs of each, alternated, on 4 cores). Exports are unchanged.

- A link that a PDF prints over two lines is joined from the PDF's own link
  annotation when it is clickable, so it no longer keeps a space at the line break
  ("https://osf.io/ 5s8kv", "github.com/fishR-Core-Team/ FSA", "osf. io/2y34r/",
  "htt ps://github.com/..."). The rules that judge a break by the words around it
  read a short identifier with prose after it, a word in capitals, a file extension
  they do not list, a value broken inside its digits and letters, and a link printed
  without "https://" as the end of the link. A break is now joined, with no space,
  when the target of one of the PDF's link annotations runs on through it: inside a
  region, between two regions (a column or page break) and in a reference entry.
  Where no target runs through a break, the rules decide as before, so a link that
  is not clickable reads as it did. A wrap hyphen that the target does not have is
  dropped at a region break ("github.com/Betha-" + "nyL/…"). A target that runs on
  past the next word joins only when that word ends its line and the text joined
  is shaped like a link, so two words of prose that spell the start of a host
  ("Creative" + "Commons" beside a creativecommons.org licence link, "The" +
  "Guardian") stay apart. In a fast text-layer run of 290 papers (the 190 of the
  gold cohort and 100 of the scienceverse/papers corpora that cite a repository),
  86 sentences change, each inside a link and none in prose; 22 reference DOIs
  that the wrap had cut ("10.1016/j.j", "10.1146/ann") are read whole. One
  reference that links a book chapter's page now gets the DOI with the chapter's
  name after it ("10.4324/9780203113110-6/governing-biosecurity-…"), where it had
  none, as a DOI may hold a "/". Against the gold cohort's URL labels, 13 wrapped
  links keep a space, against 17, and the core metrics are unchanged but for the
  reference DOI recall (0.900 to 0.901). Of the 73
  wrapped repository links the 100 papers annotate, 72 are whole, against 68; the
  other is lost to a text-layer region that reads the next line's tall letters.
  metacheck's own link repair (scienceverse/metacheck#640) changes none of their
  40,313 sentences, against 4.
- A DOI read from a publisher link no longer keeps the link's query:
  "…/doi/abs/10.12968/bjca.2019.0072?journalCode=bjca" gives
  10.12968/bjca.2019.0072, as do "?via%3Dihub", "?download=true" and
  "?casa_token=…" (one reference of the gold cohort). A DOI holds no "?name=". A
  link joined whole across a line break exposed it.
- A word hyphenated at a page or column break is joined like one hyphenated at a
  line end: "edu-" and "cated" on two pages read "educated", where they read
  "edu- cated".
- Table and figure captions in Dutch, German, French, Spanish, Portuguese, Italian,
  Polish and the Scandinavian languages ("Tabel 1", "Tabelle 1", "Tableau 1",
  "Figura 1", "Abbildung 1") reach their table or figure. They were left in the
  body text, and the tables had no caption or label.
- A title printed in two languages on rows of their own is exported in its first
  language in fast mode, not as one title running through both, and the subtitle of
  the second version is no longer joined to the first.
- A subtitle opening with "A" ("A systematic review") is kept; names such as "Li
  Wei" are not read as roman numerals of a series; the "*" of "A*" stays in a
  title; and a journal's name inside a word of the title ("Nature" in "signature")
  no longer marks the title as a masthead.
- Only the author whose symbol stands at the correspondence note is flagged as
  corresponding. With "* Corresponding author … † These authors contributed
  equally" in one footnote, the † authors were flagged too.
- E-mail lists in braces (`{alice, bob}@uni.edu`) give one address per name; an
  author with a compound given name ("Mary Ann", "Mary-Ann") matches
  `mary.smith@`; and a "pg" that OCR read for an envelope keeps marking the
  corresponding author's address.
- "Correspondence to:", "Corresponding author:" and "E-mails:" lines are cut from
  affiliations, a UK postcode no longer costs an affiliation its city, and
  "supported by NSF and NIH" names two funders where the pair was dropped as
  author initials.
- A printed byline of more than 64 authors is no longer cut to 64 in fast mode.
  The cap is for a generative model that loops on its output; it now applies to
  model output only.
- A name suffix stays with the family name ("Smith Jr.") in the authors read from a
  CRediT statement or a printed "How to cite" line, a group name there fills no
  person, and that line is found on the first page read, not only on page 1 of the
  PDF (`--pages 5-12`).
- "(Smith, 2020a, b)" and "Lansbury and Mayes (1996a,b)" link both works;
  "O’Brien" and "O'Brien" are one name; and "Eqs. (1)-(3)" and "Equations (2) and
  (3)" link every equation they name.
- Two references that share a title, or whose titles one contains the other, no
  longer take the same row of the reference list. Both lost their numbered
  citations when they did.
- A reference wrapped across a column or page no longer exports the line break
  inside its title, authors or container.
- A single reference whose title opens with a number ("24 Hours in A&E") keeps the
  number; a year in the title of a work "in press" is not taken as its year;
  "retrieved" inside a title is not read as an access date; and a numbered entry is
  not split at "2. überarb. Aufl.".
- A footnote whose number the text layer joins to its first word ("10Beginning …")
  or that is marked with "∗" (U+2217) gets its label and its link from the text.
- The rows of a table nested in a cell of an HTML table are no longer read a second
  time as rows of the outer table.
- An eLife article's own DOI is selected over the numbered DOIs of its abstract and
  digest (`…/eLife.00013.001`), and "Let F(x) = 3" is not exported as an F statistic
  with `x` degrees of freedom.
- `bibr.Chewer`: a `chew()` from a second thread while another is running waits for
  it. It used to start on the running loop, process the file beside the other, and
  raise, so the file was read and its result thrown away.
- An LLM that answers `keywords` or a funder's `award_ids` with one string is read
  as one keyword or award, not one per character.
- Two more inputs that took too long: a first page of thousands of tiny regions
  (2,000 took 20 s in the front-matter region lookup), and a footnote-mark range
  such as "1 – 3000000".
- A DOI printed with typeset hyphens (U+2010, U+2011, an en dash or a minus sign) is
  read whole. The DOI pattern stopped at the first of them, so
  `10.1234/s1‐2020‐01838‐x` was selected as `10.1234/s1`.
- A text-layer region whose font is broken is no longer accepted because it also
  holds one unmapped glyph: only the marks bibr inserts are left out of the
  usability check, not the U+FFFD characters the PDF itself carries.
- "(Smith, 2020, 2021)" links both years when one of them is ambiguous between two
  Smiths. The year already linked hid the other from the resolver.
- JATS tables: a cell spanning columns or rows fills every slot it covers, as in HTML
  and DOCX tables, instead of shifting the rows below it to the left. A JATS body
  with several reference lists and no back matter reads all of them, not the first.
- DOCX: text boxes written by Word 2010 and later (`mc:AlternateContent`) and VML
  text boxes are read; a word split across formatting runs inside a text box stays
  one word.
- EPUB: a self-closing `<title/>`, `<script/>`, `<style/>`, `<ul/>` or `<textarea/>`
  in a chapter no longer swallows the text after it (the whole book, for the first
  three).
- A DOCX reference list with a long hyphenated run of capitals ("A-B-C-…") no longer
  takes exponential time in the entry-start pattern (24 hyphens took 10 s), and an
  unbroken CJK row of several thousand characters no longer takes seconds in the
  front-matter address pattern.
- `$$\text{hello {world} foo}$$` is unwrapped like any other `\text{}` wrapper.
- A display formula holding a statistic that an earlier pass already read
  (`$$t = 2.1, p = .03$$`) no longer yields `t = "2.1, p = .03"` and a duplicate `p`.
- "10 pg ml" near an e-mail address is not read as a corresponding-author marker.
- The geometric reference tagger's gate declines a NaN score instead of reading it
  as zero.
- A reference the parser's tokenizer reduces to no tokens (zero-width characters
  only, with a BERT-normalizer bundle) no longer fails its whole batch, and the CRF
  segmentation fallback keeps a reference whose first tag is lost where two windows
  meet.
- `CROSSREF_REDIS_CACHE` works across `asyncio.run` calls and across threads with
  their own loops. The shared client's Redis connection belonged to the first loop,
  and later lookups failed with "Event loop is closed" and went to Crossref again.
  The ROR client likewise keeps one HTTP pool per live loop instead of dropping and
  rebuilding it on every switch.
- The native NuExtract backend connects with the 5 s connect timeout of the other
  providers, not twice `LLM_TIMEOUT_SECONDS`.
- Shutdown and cancellation: classifier resources closed while they are still
  loading no longer end up loaded; Ctrl-C while the OCR consensus server starts
  closes the progress display and the recognizers already built; a managed
  llama.cpp or Rapid-MLX OCR server is stopped even when closing its HTTP client
  fails; the cloud OCR client closes its SDK connection pool; `bibr demo` stops the
  model servers it started when Gradio exits; a second Ctrl-C during a remote
  batch's drain keeps the outcomes of the jobs that had finished.
- The front-role classifier loads off the event loop (about 4 s on the first request
  of each `bibr serve` worker), and cloud OCR encodes page crops off it.
- `bibr chew paper.pdf | head` no longer ends in a `BrokenPipeError`
  traceback (exit 141), and Ctrl-C during `bibr chew` prints `Interrupted.`
  (exit 130) in place of two chained tracebacks.
- An `-o` that cannot be written is reported before any model loads (exit 2)
  instead of as a `PermissionError` traceback from the first write.
- `bibr config example > .env` wrote a file python-dotenv could not parse (long
  comments were folded at the terminal width) and that set `OCR_BACKEND=paddle`
  and `LLM_PROVIDER=google`, which took a working fast install out of fast mode.
- `--pages abc` says what a page range looks like instead of `invalid literal
  for int()`, and a range past the last page names the page and the page count
  in 1-based numbers.
- `bibr preset rm` and an overwriting `bibr preset save` without a terminal
  name `--yes` / `--force` instead of ending in an `EOFError` traceback.
- The third progress stage reads "Reading the PDF text layer" on the text-layer
  route; it said "Reading text (OCR)" while no OCR model ran.
- `bibr setup` no longer prints "Setup complete!" after a failed connection
  test or test extraction, no longer writes an OCR backend that cannot start
  when every default is accepted in `--advanced`, and no longer shows
  tracebacks and retry log lines between its questions.
- The web demo shows what went wrong (a scan, an unreadable file, an
  unsupported type) and what to do, where it showed a red "Error" badge; a busy
  port and Ctrl-C after a run no longer print tracebacks.
- The example notebooks read fields that exist in schema 12 (affiliations
  through `affiliation[].author_ids`, the version from
  `extraction.producer.version`) and no longer print empty values.
- LIMITATIONS: the "Runs on" cells of the extraction-model table match the
  model registry (the 4B model is the default wherever one of its builds fits;
  the 2B model is offered in advanced setup and used on a Mac with too little
  memory for the 4B).
- **A request no longer hangs when the inference worker dies under it.** Every
  request in flight on the worker is answered at once with a `503` whose detail
  has the code `inference_worker_stopped` (which `bibr batch --serve-url`
  resubmits, as it does a job whose replica died), `/health` answers `503` instead of
  `ok`, and new requests get a `503` until a worker is ready. With
  `PIPELINE_RESTART_WORKERS=false` (the default) the server then stops with exit
  status 1 for its supervisor to restart; `PIPELINE_RESTART_WORKERS=true`, an
  unsupported opt-in under LitServe, now starts a new worker in place.
- Ctrl+C on `bibr serve` lets the requests in flight finish (within uvicorn's
  30-second graceful shutdown) before the worker stops: the worker no longer
  takes the terminal's SIGINT itself, and is asked to exit rather than
  terminated.
- A fast run's abstract no longer takes in a companion summary printed under
  its own heading (such as Highlights or a Simple Summary), a version in
  another language or script printed right after it, or its own "Abstract"
  label. It keeps the full stop the tagger left after each paragraph, and an
  opening sentence the tagger cut off a region the layout calls an abstract.
  When the tagger finds no abstract, a layout abstract region that also reads
  as one (an abstract heading, or a keywords line after it) is exported.
- A fast run's title no longer opens with a running head, a chapter label or
  a rubric printed above it.
- A fast run reads the abstract from a later window when the first window
  holds only a short abstract the tagger is unsure of, reads an abstract cut
  by the end of its window on from the next page, and takes the longer title
  a later page reprints when the title page's was read in part.
- A fast run's authors no longer include the names in the paper's own
  citation line, a person an institution is named after, a place in an
  address, a role e-mail address's owner (such as an editorial office) or a
  stranger an author note names. A name inverted as "Family, Given", a
  surname printed in capitals, a given name a region break cut off, the last
  name of a keyed list and a name only an e-mail address spells are read as
  printed, and a name printed with its family twice keeps both parts.
- A line-end hyphen next to a digit is kept: "COVID-19", "IL-6" and "12-month"
  no longer lose their hyphen when the PDF marks it as a soft hyphen, and a
  suspended one at a line end keeps its word break ("5- and 10-year").
- Ukrainian words wrapped at a line end are joined again; Russian text keeps
  being judged by the Russian lexicon.
- A short text-layer line with a few unmapped accented letters (a byline) is
  read, with U+FFFD for each, instead of being left empty.
- A PDF whose generated word spaces pdfium boxes far from their gap no longer
  reads with its words run together.

### Security

- The lock moves to soupsieve 4.1 on Python 3.11.5 and later, with a constraint
  floor of 4.0 in `pyproject.toml`. Earlier releases take polynomial time to match
  a selector with descendant combinators on deeply nested markup (CVE-2026-126190),
  and bibr runs such selectors (`thead tr`) on the tables of HTML it is given.
  soupsieve 4 needs Python 3.11.5, so Python 3.11.0 to 3.11.4 keep 2.10. soupsieve
  4.0 also stops looking inside `template` elements, which bibr does not select in.

- The lock moves the OpenTelemetry packages to 1.45.2 (0.66b2 for the beta ones).
  `opentelemetry-api` 1.45.1 takes polynomial time on a crafted `traceparent`
  header in `TraceContextTextMapPropagator.extract()` (CVE-2026-126360). bibr does
  not import OpenTelemetry itself; the `mcp` and `vllm` extras bring it in.
- A few kilobytes of ePub can no longer hold validation, and with it the event loop,
  for minutes. The rewrite of self-closing tags backtracked cubically over a run of
  unclosed tags (3 KB took half a minute); it is now linear. A self-closing tag with
  a raw `<` inside an attribute value, which XHTML does not allow, is left as it is.
- A PDF page with a very large MediaBox and one white or transparent string no longer
  allocates gigabytes in hidden-text detection: those renders are capped at 4,000
  pixels on the long side. Pages up to 4,000 pt render as before.
- A DOCX or ePub whose members are compressed with bzip2 or LZMA is refused before
  any member is read. OPC and OCF allow only stored and deflated members, and on some
  Python builds the others inflate past the byte caps when their declared size lies
  (591 bytes took 815 MiB). `bibr chew -` applies the same check to piped input.
- A JATS contributor whose `rid` repeats one affiliation thousands of times gets that
  affiliation once, not a string of gigabytes. An affiliation a contributor cites
  twice, by any route, is likewise listed once.
- Flattening `_{…}`, `^{…}` and `\text{…}` in math text is linear in a run of unclosed
  braces (120 KB took 12 seconds), with the same result, and so is finding where a
  Word reference list ends in a document of many paragraphs.
- Managed model servers are addressed as `127.0.0.1`, the address they bind, instead
  of `localhost`. Where `localhost` resolves to `::1` first, another local user
  listening there on the server's port received the per-launch key and the documents.
- `bibr setup` runs `python -m pip` and its onnxruntime probe with `-P`, so a `pip.py`
  or `onnxruntime.py` in the folder it is run from is not imported. The command it
  prints is unchanged.
- BibTeX export percent-encodes `^` in `doi`, `url` and `eprint`. TeX reads `^^5c` as
  a backslash before it expands anything, so a printed DOI could carry a command into
  the bibliography of whoever compiled the file.
- The MCP `save_paper` and `save_references` tools refuse a hidden file or directory
  below the allowed directory (`.mcp.json`, `.claude/settings.json`, `.git/…`), so an
  agent following instructions injected by a paper cannot plant tool configuration.
  An allowed directory that itself lies under a dot-directory still works.
- A `chew_url` refusal no longer names the address a host resolved to, which let an
  agent read private DNS answers for internal names; the address is logged instead.
- `bibr demo` gives Gradio a private temp folder (`bibr-demo-*`, mode 0700, removed on
  exit) unless `GRADIO_TEMP_DIR` is set. Gradio's default is the shared `<tmp>/gradio`,
  which another local user can create first and own.

## [0.8.0] - 2026-10-30

bibr's 4B extraction student is now the revision retrained with pointer answers,
pinned to a Hub commit in every build, and the `vllm` extra moves to vLLM 0.32.0,
which fixes a published advisory in 0.31.0. `bibr setup` now picks the local LLM,
OCR and memory mode from the GPU card, and bibr sizes its prompts to the context
window of an external Ollama or llama.cpp server. Word reference lists, running
heads read from the PDF text layer and a long batch's memory are fixed too. The
export moves to schema 12.3, which only adds keys. See Changed for the new
defaults.

### Added

- The 4B student's W4A16 build (`scienceverse/bibr-extract-qwen35-4b-W4A16`,
  4-bit weights, a 3.8 GB download) is in bibr's model registry, served by
  vLLM with at most 64 sequences. It passed 218 of 252 development papers,
  level with the bf16 build of the same revision on the same machine, and
  needs half its memory. `bibr setup` now recommends it for Linux NVIDIA cards with 10–19 GB,
  where it replaces the 2B student, and recommends the bf16 4B from 20 GB
  (was 12).
- `LLM_LOCAL_MIN_VRAM_GB` sets the minimum budget of the managed vLLM LLM
  server's model, for a model bibr's registry does not list (a local path has
  no minimum, so a start that cannot fit used to be launched and fail inside
  vLLM). For a local copy of the 4B student's W4A16 build it is 6.0 GiB on
  vLLM 0.32 (6.25 on 0.31), served with `--max-num-seqs 64`; the configuration
  guide has the settings. For a model the registry lists it can raise the
  minimum but not lower it: a lower value is ignored with a warning, so a
  value left from a local build never starts the bf16 4B student below its
  own minimum.
- `LLM_VLLM_SPEC_DECODE` sets speculative decoding for the managed vLLM LLM
  server: `auto` (the default), `none`, `mtp` or `dflash`. With `auto`, the 4B
  student's builds start with MTP (3 tokens drafted by the model's own
  multi-token-prediction layers, with `--no-async-scheduling`) when the server
  stays up for the whole run and its budget is at least MTP's minimum, 12.0 GiB
  for the bf16 build and 7.25 GiB for the W4A16 build; otherwise without it,
  and `auto` never refuses a start. The server stays up when no managed
  PaddleOCR-VL server takes turns with it (cloud OCR, an OCR server at
  `OCR_BASE_URL`, or OCR on llama.cpp). With one server for the run on the 252
  development papers (vLLM 0.32.0, OCR read from a cache, the pinned bf16
  build), MTP passed 218 against 219 without it on an RTX 3090 and 218
  against 218 on an RTX 5090, the LLM stage took 0.80x and 0.74x as long, and
  papers an hour rose 5.7% and 12.1%. In bibr's default plan on cards up to
  64 GB, where the LLM server restarts every chunk to take turns with
  PaddleOCR-VL, `auto` leaves MTP off: on emulated 12 and 16 GB cards (the
  previous revision's W4A16 build) each MTP start took 51 s instead of 37 s
  and 48-paper batches ran 5.0% and 8.6% slower, with the same scores (40 and
  39 of 48 against 39 and 40). It has not been measured in the 24 GB swap
  plan. `mtp` uses MTP at every start and needs its minimum. `dflash`
  (opt-in) uses DFlash with 7 drafted tokens from `z-lab/Qwen3.5-4B-DFlash`, a
  separate 1.27 GB model pinned to revision `9a1996cc`, for the bf16 4B only,
  with a 13.5 GiB minimum: 220 against 219 and 217 against 218 on the same
  runs, the LLM stage 0.72x and 0.64x as long, but about half the KV cache
  capacity. A `--speculative-config` in `LLM_VLLM_EXTRA_ARGS` replaces bibr's
  choice.

### Added — export schema 12.3 (additive)

The export moves to schema `12.3`, which adds optional keys and receipt values;
every 12.2 export is still valid input for the 12.x reader.

- `OCR_NATIVE_TEXT_HEADER_FOOTER=true` reads running heads and page footers
  from the PDF's text layer instead of OCR, and `OCR_NATIVE_TEXT_FORMULA_NUMBER=true`
  does the same for equation numbers that read like "(12)", "(3a)" or "(iv)".
  The header/footer setting is on by default (see Changed); the formula-number
  one stays off. A header or footer stays with OCR when its text is
  in a right-to-left script (the text layer reverses brackets and digits), when
  it is a first-page masthead drawn partly as an image or barely covered by the
  text layer's glyphs, and on a scanned page: one whose text is mostly an
  invisible OCR layer, or one a page-sized image covers under a visible OCR
  layer.
- The opt-in `extraction.regions[]` rows name where each region's text came
  from: `source` is `text_layer` or `ocr`, and `ocr_backend` names the OCR
  backend that read an `ocr` region, including a consensus or escalation
  recognizer whose reading replaced the primary one.
  `extraction.settings` records `native_text_header_footer` and
  `native_text_formula_number`. The keys are new in schema 12.3 and omitted
  when absent.
- A DOI that the PDF carries only in text it never prints (white on white,
  under a logo) on page 1 or 2 is kept in the identity receipt as an
  agreement-only `hidden_text` candidate; on a later page it is removed with
  the rest of the hidden text and leaves no row. It never names the paper on
  its own; when it matches the DOI chosen from printed evidence, its
  `semantic_context` is `hidden_text_agreement`.

### Changed
- bibr's 4B extraction student is now the revision retrained with pointer
  answers for the two front-matter calls, from each repository's `pointer-v1`
  branch: bf16 `9199424d`, W4A16 `a32f2048`, GGUF `0aa228e8` and MLX 8-bit
  `432b8cd8`. On the 252 development papers the bf16 build passes 218, against
  217 for the previous revision (`6ab47a4e`) on the same machine (+0.4 points
  [−0.8, +2.0]); the W4A16, GGUF Q8_0 and GGUF Q4_K_M builds pass 218, 218 and
  217, each within the −4 point rule of the bf16 build. The 216/252 and the
  2.8 points behind Qwen3.8-27B in the docs belong to the previous revision.
  `LLM_POINTER_OUTPUTS` stays off by default: with it on, first-author
  accuracy is lower (−0.015 [−0.031, −0.003]), and on 3 papers bibr's
  resolver took a wrong span of the text as the abstract without a warning.
- Every 4B build is pinned to a Hub commit. `llama-server -hf` and the MLX
  servers (vllm-mlx, Rapid-MLX) always download a repository's `main`, which
  still holds the previous builds, so bibr now downloads the pinned GGUF and
  MLX files into the Hugging Face cache itself and starts the server on the
  local copy, under the same model id. vllm-mlx serves that copy, and any
  local MLX directory in `LLM_LOCAL_MODEL`, as a text model: on its own it
  would take the `image_token_id` in the build's `config.json` for a vision
  model and fail to load it. A cached build starts offline; an uncached one
  offline stops with the `hf download` command that fetches it.
  `LLM_LOCAL_MODEL` may now be a local `.gguf` file for llama.cpp, and
  `bibr chew --dry-run` counts a pinned build as cached only at its commit.
  The configuration guide shows how to run the previous revision.
- The `vllm` extra and bibr's `uv tool run` fallback now use vLLM 0.32.0 (was
  0.31.0) for the managed LLM and PaddleOCR-VL servers. The 4B student's vLLM
  builds now run with at most 64 sequences (the bf16 build had 128), and their
  minimums, measured again with vLLM 0.32.0 as below, are 11.0 GiB for the bf16
  build (was 12.25) and 6.0 GiB for the W4A16 build (was 6.25); the 2B's 6.25
  GiB is the vLLM 0.31.0 figure. On the swap path a start needs 12.75 GiB free
  for the bf16 4B and 7.75 GiB for the W4A16 build; a server that stays up for
  the run needs 17.25 and 12.25 GiB while bibr's models hold 0.5 GiB. So on a
  24 GB card with no desktop, the bf16 4B now starts beside a PaddleOCR-VL
  server of about 5.4 GB at `--ocr-url` (0.48 of the card, 11.3 GiB, below
  MTP's minimum, so without MTP). With a 0.5 GiB desktop on the card as well
  it is still refused (17.16 GiB free, 17.25 needed). Beside bibr's models at
  0.5 GiB, a free 24 GB card now gives 0.71 and a
  free 32 GB card 0.78 (0.70 and 0.77 on 0.31). With one server for the run on
  the 252 development papers (the pinned bf16 build), vLLM 0.32 at 64 sequences
  passed 219 against 220 on 0.31 at vLLM's default 256 (−0.4 points [−1.2, 0]),
  at the same speed. On emulated 12 and 16 GB cards in the default plan (with
  the previous revision's W4A16 build and its minimum still at 6.25 GiB),
  PaddleOCR-VL and the W4A16 build on vLLM 0.32 finished 48 of 48 papers each
  beside a 0.5 GiB desktop. vLLM 0.32 no longer rejects a request whose prompt
  plus completion cap runs past the context window, as 0.31 did with HTTP 400:
  it lowers the cap to what is left. A prompt longer than the window is still
  rejected, with the message bibr reads the window from. Where bibr does not
  know the window (a server at `LLM_BASE_URL`, or a model outside the registry
  started without `--max-model-len`) and an answer stops at it, the call failed
  as truncated where 0.31's 400 let bibr cut the input and ask again. bibr now
  reads the window then from the server's `/v1/models` (vLLM's
  `max_model_len`, once per server and model) and asks again with the input cut
  to fit. An answer that stops short of the window, and a server that lists no
  window, still fail the call as truncated.
- The managed vLLM LLM server's minimum is now the budget each published
  model was measured to need on an RTX 3090 with vLLM 0.31.0: a first start,
  before vLLM has filled its compile cache, that serves one 32,768-token
  request. It is 12.25 GiB for the 4B student and 6.25 GiB for its W4A16 build
  and for the 2B (it was the card sizes setup offers them on, 12 and 8 GB).
  On the swap path a start needs that budget free, plus what vLLM takes beyond
  it while starting and 1 GB for bibr's models: 14.25 GiB for the 4B, which a
  16 GB card no longer has once bibr's models have grown, and 8 GiB for the
  W4A16 build. A server that stays up for the run (any other OCR) needs 6 GB
  less what bibr's models hold in place of that 1 GB: 18.75 GiB for the 4B and
  12.5 GiB for the W4A16 build while they hold 0.5 GiB. An 8 GB card, with
  about 7.6 GiB free to CUDA (about 7 GiB beside a desktop), cannot start any
  of them unless you set the share yourself (`LLM_LOCAL_MEM_FRACTION`), and
  that works only when nothing else, such as a desktop, uses the card. (These
  are the vLLM 0.31.0 figures; the vLLM 0.32.0 entry above has this
  release's.)
- On Linux NVIDIA cards below 10 GB, `bibr setup` now runs both OCR (GLM-OCR)
  and the 4B student's Q8_0 GGUF build on llama.cpp, which you install. Such
  cards used to get the 2B student on vLLM from 8 GB, whose starts need more
  memory than an 8 GB card has free. On an emulated 8 GB card with 0.5 GiB
  taken by a desktop, the llama.cpp pair finished 48- and 100-paper batches
  (with the fix below), and the Q4_K_M build that cards below 7 GB get
  finished 48 papers on an emulated 6 GB card. Emulated means an RTX 3090
  with its free memory cut to the card's: the sizes were tested, not the
  speeds of those cards.
- CUDA cards below 12 GB now run bibr's aggressive memory mode (was 8 GB and
  below) when bibr manages the LLM server on the same card (`--llm local`,
  `vllm` or `llama-cpp`). Aggressive mode unloads bibr's own models before each
  start of the LLM and processes 3 papers a chunk. A cloud or remote LLM with
  local OCR, or `--no-llm`, keeps the rule from before: balanced from above
  8 GB, with batches of 8 and the streaming back half. On an emulated 10 GB
  card with a desktop, the W4A16 build's 16 starts found 8.76 GiB free each
  time (8 GiB needed) and the 48-paper batch finished. In balanced mode
  bibr's models held 2.0–2.4 GiB at the LLM's later starts on an emulated
  12 GB card, which on a 10 GB card would leave less than 8 GiB from the
  second chunk. The 12 GB card stays balanced:
  it finished 100 papers with a desktop, its last starts finding 8.6 GiB free.
- In the aggressive memory mode, a managed llama.cpp LLM server now always
  stops before a managed GLM-OCR server starts (the LLM stage restarts it).
  Under the free-memory rule (under Fixed) it stayed up whenever 3.25 GiB was
  free, which left bibr's own GPU models too little room while OCR ran: on an
  emulated 10 GB card with a 0.5 GiB desktop the LLM stayed up, bibr's models
  had about 1.97 GiB against the 3.1 GiB or so they reach in aggressive mode,
  and the layout model split its batches on running out of memory 75 times
  over 48 papers. An emulated 8 GB card, which stopped the LLM in every chunk
  after the first, split 26 times on the same papers and ran 149.5 papers an
  hour, against 148.2 for the 10 GB card with the LLM resident, so stopping
  cost no measured speed. Both runs read the model files from a warm page
  cache; on a machine with little RAM and a slow disk each restart reads the
  GGUF again. This changes Windows 10–11 GB NVIDIA cards, pre-Ampere 11 GB
  cards (RTX 2080 Ti, GTX 1080 Ti), `--llm llama-cpp` below 12 GB and any run
  that sets the aggressive mode itself (`--memory aggressive` or
  `PIPELINE_MEMORY_MODE=aggressive`) with a managed llama.cpp LLM, on a card
  of any size; on 6–9 GB cards the LLM already stopped in every measured chunk
  after the first. The balanced and keep_all modes keep the free-memory rule.
- On Linux and an Ampere or newer NVIDIA card of 10–11 GB, `bibr setup` now
  runs the 4B's GGUF Q8_0 build and GLM-OCR on llama.cpp, in the aggressive
  memory mode and without the `vllm` extra, when it finds on PATH a CUDA build
  of `llama-server` (or of the unified `llama` binary) that can start CUDA and
  whose `--version` build is 11282 or newer, the build behind every llama.cpp
  batch run for the defaults. On an RTX 3090 cut to 10 GB beside a 0.5 GiB
  desktop, that pair ran 148 papers an hour against 85 for the W4A16 build on
  vLLM, which restarts two vLLM servers every chunk, and passed 40 of the same
  48 papers against 39. That run kept the LLM up between chunks; stopping it
  for each chunk's OCR, as above, the same pair cut to 8 GB ran 150 papers an
  hour over 48 papers and 141 over 100. Setup prints the server and its build,
  and `bibr setup --advanced` gives the W4A16 build instead. A server it finds
  but does not use (a Vulkan, HIP or CPU build, a CUDA build that cannot start
  CUDA on the installed driver, an older or unreadable build, or a probe that
  timed out) gets one line saying why, and setup keeps W4A16. `--llm local`
  never reads PATH and keeps W4A16 on these cards, so after setup picked the
  pair, run plain `bibr chew` (or `--llm llama-cpp`): `--llm local` would start
  vLLM with the GGUF build setup wrote, which vLLM cannot serve. After a
  failed local server test the wizard now suggests `bibr chew`, which uses the
  backend setup wrote, instead of `bibr chew --llm local`.
- On Linux the automatic OCR chain (`OCR_BACKEND` unset or `paddle`) now runs
  GLM-OCR on llama.cpp whenever the run's LLM runs on llama.cpp, the pair
  `bibr setup` writes: bibr hands GPU memory between two vLLM servers or two
  llama.cpp servers, but not between PaddleOCR-VL on vLLM and a llama.cpp LLM.
  `--llm local` on a card of 8.0–9.75 GiB used to start PaddleOCR-VL on vLLM
  beside the llama.cpp LLM, a pair no run measured. An explicit
  `OCR_BACKEND=paddle-vllm` still starts PaddleOCR-VL.
- NVIDIA cards older than Ampere (compute capability below 8.0: Turing,
  Volta, Pascal) now run the extraction LLM and the automatic OCR on
  llama.cpp, in `bibr setup` and for `--llm local`. bibr's vLLM models are
  bf16, which vLLM 0.31 and 0.32 serve only from compute capability 8.0; on an older
  card it does not refuse them but casts them to float16 with a warning, a
  path bibr has not been tested on. No batch on a Turing or Pascal card has
  been recorded with either runtime: this is a conservative routing rule.
  When nvidia-smi cannot report the compute capability, routing is as before;
  an explicit `--llm vllm` or `OCR_BACKEND=paddle-vllm` still starts vLLM.
- Setup counts a card that reports up to 0.25 GiB under a size (an RTX 5070
  reports 12,227 MiB) as that size, for the model it recommends and for its
  memory mode. Such cards used to get the next smaller tier. PaddleOCR-VL's
  8 GB minimum has no such slack, so an RTX 4060 (8,188 MiB) keeps GLM-OCR.
- `bibr setup`'s recommended plan for an NVIDIA card on Linux (x86_64,
  compute capability 8.0 or newer, or unreadable) now installs the `gpu`
  extra and makes `onnxruntime-gpu` the onnxruntime build that loads. Without
  it, every ONNX model ran on the CPU beside an idle GPU (169 against 591
  papers an hour on an RTX 5090, without and with the extra). Every run
  behind the plan's defaults had the extra: layout and sentence splitting ran
  on the GPU, and the NER reference parser did too in the balanced memory
  mode, while the classifiers stayed on the CPU. In a source checkout with
  `uv.lock` the plan now installs what was measured (`onnxruntime-gpu`
  1.26.0); an install from PyPI gets the newest `onnxruntime-gpu`, which no
  run has used. Windows, Linux on Arm and cards older than Ampere, where no
  run with `onnxruntime-gpu` has been measured, are left as they were. After
  an update, keep `--extra gpu` on `uv sync` (see the tester guide's
  "Updating").

- ROR matching no longer throttles itself to 50 requests per 5 minutes when no
  client ID is set. ROR limits each IP address to 2000 requests per 5 minutes
  and does not enforce its lower anonymous limit, so the default budget is now
  1000 requests per 5 minutes per process, half the per-address limit (2000
  with `ROR_CLIENT_ID`; `ROR_REQUESTS_PER_5MIN` still sets it). With
  enrichment on, a batch spent the 50 requests in its first minute, and later
  papers that needed a new ROR request waited out the 60 s
  `ROR_ENRICH_TIMEOUT` and kept few affiliation matches. A string whose lookup
  cannot start before the paper's ROR time budget ends is now left unmatched
  at once instead of holding the paper until the timeout. The
  `ROR_MATCHING_FAILED` warning gives its reason as "request budget spent", so
  it is not confused with "rate limited", the backoff after ROR answers 429.
- A 429 from ROR now also halves that process's ROR request budget, not below
  50 (or `ROR_REQUESTS_PER_5MIN`, if lower); the first lookup after an hour
  without a 429 doubles it back, and the next doubling needs another such
  hour, up to the configured budget. Several bibr processes behind one IP
  address then settle under ROR's 2000 requests per 5 minutes instead of
  drawing a 429 every window. The pause after a 429 is unchanged: its
  `Retry-After`, at most 5 minutes (api.ror.org sends none, so 5 minutes). A
  403, which ROR answers only for addresses it has blocked, now pauses ROR
  lookups for 5 minutes without halving, logs a warning that quotes ROR's
  answer, and reads "blocked (HTTP 403)" in `ROR_MATCHING_FAILED`; before,
  every later lookup was still sent and logged only at debug level. The
  deployment guide now says the budget is per process: with N bibr processes
  behind one address, set `ROR_REQUESTS_PER_5MIN` to at most 2000/N.

- A Word manuscript's reference list is now segmented by its own paragraphs,
  one entry each, instead of by the configured reference segmenter (by
  default an LLM call), when the list is under a heading that is a reference
  list's name ("References", "7. Literature Cited") and its paragraphs pass a
  structure check: at least three entries, nine in ten with a year, the list
  ending at the first table, figure, appendix or supplement heading under the
  references heading. On 936 PsyArXiv Word manuscripts run with the 4B model
  on a GPU, that LLM call produced a median of 1,277 output tokens per
  manuscript (mean 1,600). Entries joined by line breaks within one paragraph
  are split at them when every line opens like an entry and gives a date. A
  list that fails the check (entries hard-wrapped into several paragraphs,
  floats the end rule missed) goes to the configured segmenter as before.

- Running heads and page footers of born-digital PDFs are now read from the
  text layer by default (`OCR_NATIVE_TEXT_HEADER_FOOTER=true`), which cuts OCR
  requests per born-digital paper by about 42% with no change in the scored
  fields on born-digital papers or scans. Set it to `false` to OCR them as
  before.
- A DOI found only in text the PDF never prints is agreement-only and is never
  selected on its own. A paper that prints no DOI and carries one only in
  hidden text, such as a white-on-white banner, now gets a null DOI; before,
  that white text was read like any other text-layer DOI. Such a banner can
  hold another paper's DOI, left in a reused template. For a manifest that
  expects the hidden DOI, identity now raises the blocking
  `VAL_EXPECTED_ID_MISSING`, or `VAL_EXPECTED_ID_MISMATCH` when the pages print
  another DOI that could name the paper. A manifest that only requires a DOI
  gets the blocking `VAL_EXPECTED_ID_MISSING` when no printed DOI can name the
  paper. In both cases the export goes to `_quarantine/identity_conflict/`,
  and its receipt records the `identity_conflict` disposition. A hidden DOI
  that differs from the printed one no longer makes the selection
  `VAL_DOI_AMBIGUOUS` with no DOI, so the printed DOI is selected.

- Anthropic vision OCR (`--ocr anthropic`) asks for one output token per 32 pixels of
  each region crop at 200 DPI (scaled with `LAYOUT_DPI`), at least 2,048 and never more
  than `OCR_VISION_MAX_TOKENS`, instead of the full setting for every region. A model
  that loops on a small region now stops after 2,048 tokens instead of 16,384 (one
  footer line took 43 s and was discarded). The log line of a cut-off answer names the
  cap and the crop size. Gemini and the OpenAI backend keep the full setting, because
  their thinking or reasoning tokens count against the same limit.

### Security

- vLLM 0.31.0, which the `vllm` extra pinned, has a published advisory
  (PYSEC-2026-4319, a denial of service through its penalty handling), fixed
  in 0.32.0, which the extra now pins. CI's dependency audit does not install
  the `vllm` extra and did not report it; `pip-audit` on the extra's locked
  requirements now finds no known vulnerability (the two already documented
  exceptions aside).
- The lock moves to pyasn1 0.6.5, and the constraint floor in `pyproject.toml` with it.
  0.6.4 and earlier spend quadratic time decoding some BER input (CVE-2026-119194,
  -119195, -119196, -119197).
- The serve image upgrades apt and libapt-pkg6.0 to 2.4.15ubuntu0.1 from jammy-security
  (CVE-2026-109518, code execution via hard-link reuse); the CUDA base ships 2.4.14.

### Fixed
- Release validation and the weekly Maintenance check run their macOS core suite on
  `macos-15`, since GitHub retired the `macos-14` runner and those jobs no longer
  started. The Windows core suite passes again: its local-model, cancellation and
  ROR tests no longer assume POSIX paths.
- In the balanced memory mode, bibr no longer refuses a managed vLLM LLM
  server start that would fit once its own GPU models were released. When
  the memory free cannot start the model, bibr first releases what the
  aggressive mode releases (the layout, sentence-segmenter and NER
  reference-parser sessions, reloaded when next needed, and a resident local
  OCR server), reads the card again, and refuses only if it is still short.
  The release is logged once per chunk as a warning. On an emulated 12 GB
  card beside a 1.5 GiB desktop, 3 of a 48-paper batch's 6 starts needed it,
  each at the LLM start after the chunk's OCR (7.98, 7.85 and 7.86 GiB free
  of the 8.00 needed before the release, 9.6 after), and the batch finished.
- `--llm local` (or `LLM_BACKEND=local`) without `bibr setup` now serves the
  build setup recommends for the card when `LLM_LOCAL_MODEL` is unset. It
  served the bf16 4B on every NVIDIA card that runs vLLM, whose start bibr
  refuses below 20 GB; on a 10–19 GB card it is now the W4A16 build, and on
  llama.cpp a card below 7 GB gets the Q4_K_M build instead of Q8_0. The
  runtime and setup now pick the model, the backend, the memory mode and the
  OCR through the same rules on every card, except where setup found a CUDA
  llama.cpp server on a 10–11 GB card (above).
- On a small card, a fully local batch with both servers on llama.cpp no longer
  fails every paper after the first chunk. The LLM server outlived the chunk,
  and the next chunk's GLM-OCR server started beside it, could not allocate
  its compute buffer and refused every page (on an emulated 8 GB card with a
  desktop, 3 of 3 papers failed in each later chunk). bibr now stops the LLM
  server before that start when the memory free then cannot also hold GLM-OCR
  (2.25 GiB) and 1 GiB for its own models, and always in the aggressive
  memory mode (see above); the LLM stage restarts it.
- When the layout, sentence, reference-parser or a classifier model could not
  even open its CUDA session for lack of GPU memory, the whole chunk failed
  (`parse_failed` for the sentence segmenter). Such a model now opens on the
  CPU, with a warning, like a batch that runs out of memory later.
- The error for a model without a minimum whose free memory sat just above
  what bibr needs beside it, so that its share rounded down to 0, said it
  needed less than was free. It now counts the smallest share too.
- When a model without a minimum could not start because PaddleOCR-VL takes
  turns with it, the error said it needed the startup reserve plus 1 GB, less
  than the room bibr keeps for its own models there (6 GB less what they
  already hold). It now names that room.
- After the managed vLLM LLM server could not start for lack of GPU memory,
  every later chunk of a batch still started PaddleOCR-VL and OCRed its papers
  before the LLM start was refused again (on an emulated 16 GB card, 40 papers
  OCRed for nothing). While the LLM server is down, bibr now checks before each
  chunk's OCR whether the memory free then could start it; when it could not,
  the chunk's papers fail at once with the same error and outcome, and the
  next chunk checks again. A server already serving the model on the LLM
  server's port, which the start reuses, is never checked.
- A fully local batch on one NVIDIA card with `onnxruntime-gpu` installed no
  longer fails every paper after the first chunk. The managed PaddleOCR-VL
  server asked vLLM for 92% of the card, which vLLM needs free before it
  starts, and from the second chunk bibr's own layout, sentence and reference
  models held more than the 8% left (on an RTX 5090, 28.52 GiB free of the
  28.93 GiB asked for), so OCR could not restart. PaddleOCR-VL now asks for
  about 5 GB of the card the servers run on (0.16 of a 32 GB card, 0.21 of
  24 GB, 0.32 of 16 GB, read from the card `CUDA_VISIBLE_DEVICES` exposes),
  which also leaves room for the layout model beside it. The managed LLM and
  OCR servers run side by side only when their shares leave 6 GB of the card
  for bibr's own models; otherwise they still take turns, and the paper and
  section classifiers use the GPU only beyond the larger share and those 6 GB,
  so each restart finds its share free.
- The managed vLLM LLM server no longer fails to restart part-way through a
  fully local batch when it takes turns with PaddleOCR-VL on one card. It
  restarted at a fixed 0.85 of the card beside bibr's own GPU models, which
  grow over a batch (from about 0.5 to 3 GiB on an RTX 3090); vLLM's startup
  check still passed, but CUDA graph capture, which takes about 1.3 GiB beyond
  the share after the KV cache is allocated, then ran out of memory once bibr
  held more than about 2.2 GiB, and every paper of that chunk failed. Unless
  you set `LLM_LOCAL_MEM_FRACTION` (or `--gpu-memory-utilization` in
  `LLM_VLLM_EXTRA_ARGS`), which still wins, the share is now worked out at
  every start from the memory free then, less what vLLM takes beyond its share
  while starting and room for bibr's models to grow, with the configured share
  as the cap. That room is 6 GB less what bibr's models already hold, and at
  least 1 GB, with any OCR: 0.70 of a free 24 GB card, 0.77 of 32 GB. A server
  that stays up for the run (with cloud OCR, an OCR server at `--ocr-url` or
  GLM-OCR) usually starts in the first chunk, before bibr's models have grown;
  when it left them only 1 GB beside a PaddleOCR-VL server at `--ocr-url` on an
  RTX 5090, they ran out of memory at about 3.3 GiB, and 31 and 30 of 48 papers
  failed in two runs. Only a start that takes turns with PaddleOCR-VL, and so
  starts again next chunk, is squeezed to the model's minimum with 1 GB left
  for bibr's models. When even that does not fit, that start fails at once with
  a clear error instead of launching vLLM to crash, and while the server is
  down the chunk fails before its OCR. So the bf16 4B student cannot start
  beside a PaddleOCR-VL server of about 5.4 GB at `--ocr-url` on the same 24 GB
  card (it needs 18.75 GiB, and about 17.7 are free); its W4A16 build can. The
  error names what still runs: a model with a lower minimum, only where one
  would start (on a 10–12 GB card beside cloud OCR neither the W4A16 build nor
  the 2B does), `LLM_LOCAL_MEM_FRACTION` to choose the share yourself, or a
  llama.cpp LLM (`--llm llama-cpp`). The Qwen3.5 students now run at most 128
  sequences at once, which halves vLLM's capture sizes and lets them start on a
  smaller share. (These are the vLLM 0.31.0 figures; the vLLM 0.32.0 entry
  above has this release's, with which the bf16 4B does start beside that OCR
  server when no desktop shares the card. Beside a 0.5 GiB desktop it is still
  refused: 17.16 GiB free, 17.25 needed.)
- A nearly full GPU no longer fails papers, drops their references or sends
  their headings to the LLM. bibr's layout, sentence, reference-parser and
  section-classifier models now treat each GPU out-of-memory failure alike:
  they retry with smaller batches and, for a single page, text, reference or
  heading that still does not fit, run it on the CPU. This includes the bare
  `cudaError` that ONNX Runtime raised for a layout convolution on a nearly
  full card (the paper failed with `layout_failed`), reference-parser memory
  errors (the paper shipped without references) and section-classifier ones
  (its headings fell back to the LLM tier). Other CUDA errors still fail as
  before.

- Text that never prints no longer enters what bibr reads from the PDF text
  layer, for any region and for the DOI evidence: light text whose drawing
  changes no pixel of the page (white on white, or under a logo painted over
  it), text in invisible render mode on a born-digital page, glyphs under 1 pt,
  text outside the page's crop box, and the extra copies of a line overprinted
  for a bold look ("Sensors 2024, 24, 572" three times). Springer's hidden
  "(0123456789().,-volV)" run no longer sticks to the DOI in the running head,
  and SAGE's hidden white DOI link no longer gives a second, cut-off DOI. A
  scan's OCR layer is kept, whether hidden or filled white over the page
  image: invisible text stays on a page images cover as a scan does, and on a
  page whose characters the scan check counts as mostly invisible. White text
  on a coloured band, also one that covers only part of the line, or with a
  dark outline still counts as printed. The removed objects are reported as
  `hidden_text` furniture (rule `hidden_text/2`).
- A DOI read from a text-layer header or footer whose box cuts the printed line
  ("10.1177/117793222311603" for "10.1177/11779322231160397") no longer
  outranks the full DOI it is a prefix of. It is kept in the identity receipt
  with `rejection_reason` `edge_truncated`.

- A long `bibr batch` run no longer grows its memory from chunk to chunk.
  Freed page images and model buffers stayed in glibc's malloc arenas instead of
  going back to the system, so the process kept the high-water mark of every
  chunk: with layout on a GPU it held about 11 GiB after 48 papers and peaked at
  16-19 GiB over 200, while its heap in use stayed near 2 GiB. bibr now hands
  free heap back with `malloc_trim` after each chunk of a batch (`bibr batch`,
  `bibr chew` on several files, `chew()` or `Chewer` on a list; Linux with glibc
  only). In a 32-paper GPU batch at the default batch size of 8, the process now
  averages 6.6 GiB over the last third of the run instead of 8.4 GiB, peaks at
  7.4 GiB instead of 8.9 GiB, and no longer climbs from chunk to chunk. With
  real OCR and LLM servers on a 24 GB card the trim had no measurable
  throughput cost (-0.5%, 95% CI -3.4 to +2.2%).
  `PIPELINE_HEAP_TRIM=window` also trims between the render windows inside a
  chunk, which keeps large chunks (`--batch-size` 24 and up) lower but ran a
  24-paper chunk 20-30% slower; `PIPELINE_HEAP_TRIM=off` turns trimming off.
  Single-paper calls and `bibr serve` requests never trim.

- Each LLM call now sends the same prompt on every run. Every prompt fences
  the paper's text between marker lines whose 32-character hex boundary keeps
  a document from posing as instructions. That boundary was random per call,
  and at temperature 0 a local model's answer can depend on it: in two
  identical runs of 10 papers with a 2B model on llama.cpp (CPU, one request
  at a time), 7 of 57 LLM requests got different answers, each where the two
  prompts differed only in the boundary. With the boundary now derived from
  the fenced text (SHA-256), two such runs got the same answers to all 58
  requests they shared. Which calls run can still change between runs: the
  equation LLM fallback stops after 90 seconds
  (`EQUATION_EXTRACTION_TIMEOUT_SECONDS`) and keeps the regex equations, so a
  slower run can send fewer equation prompts. Servers that batch concurrent
  requests were not measured, such as vLLM, or bibr's managed llama.cpp
  server, which serves two requests at once (`--parallel 2`) when the build
  supports it. The boundary never occurs in the fenced text and keeps its
  shape, so LLM cache entries from earlier releases still hit. A paper whose
  text changes still gets a new boundary.

- A DOI printed in a publisher's box above the article title is found again
  when the OCR runs with the GLM profile: GLM-OCR, the Gemini, OpenAI and
  Anthropic vision backends, and any backend set to `OCR_PROFILE=glm`. The
  layout model often labels such a box as a
  table, and bibr reads the DOI from the region's complete OCR text, because
  the region summary keeps only its first 200 characters. The GLM profile
  dropped that text after normalization, so these runs never saw the box. It
  now keeps it, as the PaddleOCR-VL profile always did. Region exports
  (`--regions`) now also carry `raw_ocr_content` for GLM-profile regions. The
  GLM normalizer version moves to `glm-canonical-v2`, so OCR cache entries
  written without the complete text are not reused.

- bibr now sizes its prompts to the context window of an Ollama or llama.cpp
  server it did not start itself. The input cap is sized for cloud models
  (`LLM_MAX_INPUT_CHARS` 300,000 characters), so on an Ollama server with a
  16,384-token context a long front matter either failed the paper with HTTP
  400 "exceeds the available context size" (models run with their GGUF chat
  template) or came back without its title or authors (Ollama library models,
  which shorten an over-long prompt and answer anyway). Before the first call,
  bibr asks an `LLM_BASE_URL` server, or the `ollama` provider's server, what
  it is and how long its context is: Ollama's `/api/ps` (or the model's
  `num_ctx`), llama.cpp's `/props`. Ollama and llama.cpp then get the caps the
  managed llama.cpp server uses (`LLM_MAX_INPUT_CHARS` 24,000,
  `LLM_REF_SEG_WINDOW_CHARS` 12,000 and `LLM_MAX_TOKENS` 4,096 at 16,384
  tokens, scaled with the context), and inputs are cut to fit the window.
  When Ollama does not give its window (the model is not loaded and sets no
  `num_ctx`), or the `ollama` provider's server cannot be reached, the caps
  for 16,384 tokens apply. While the server cannot be reached or has not
  given its window, bibr asks again on a later call: after 30 seconds, then
  after twice as long each time it still has no answer, up to once every 10
  minutes. Values you set yourself are kept. A warning says when one of them
  exceeds the cap for the window; it is logged only when the window is known
  (reported by the server, set in `LLM_CONTEXT_TOKENS` or named in a
  rejection), not while the caps for an assumed 16,384 tokens apply.
- `LLM_CONTEXT_TOKENS` now also sizes those caps: for an Ollama or llama.cpp
  server, the caps follow the window you set, which wins over the window the
  server reports. `LLM_MAX_INPUT_CHARS`, `LLM_MAX_TOKENS` and
  `LLM_REF_SEG_WINDOW_CHARS` set explicitly still win over the caps.
- An external vLLM server is not sized in advance; it keeps today's
  behaviour, in which bibr learns its window from a rejected request. bibr
  asks its `/v1/models` once to tell it apart from Ollama and llama.cpp.
- llama.cpp's and Ollama's "request (N tokens) exceeds the available context
  size (M tokens)" is now read like vLLM's "maximum context length". When the
  window M is smaller than the one the call's input was cut to (or the call
  had none), the call is sent once more with its input cut, by a conservative
  token estimate, to M tokens minus the completion reserve (the call's
  `max_tokens`, or a quarter of the window when it sends none, at most half
  the window) minus 2,048 tokens for the instructions and chat template. When
  several concurrent calls overflow, each is sent again, not only the first to
  fail. A title/keywords call that still runs past the window leaves its
  fields empty and marked failed, as a truncated response does, instead of
  failing the paper. Reference-segmentation windows are also split to fit a
  known window, so the second attempt after such a rejection sends smaller
  windows instead of the same ones. For an Ollama or llama.cpp server, a
  window learned from a rejection also moves the caps to it, as the server's
  own answer would. Before, a 4,096-token window learned while the caps for
  16,384 tokens applied (Ollama's model not loaded when bibr asked) kept
  `LLM_MAX_TOKENS` at 4,096 and left the title and author calls no room for
  input: their prompts went out without any paper text and were answered.
- A call whose context window leaves fewer than 256 tokens for its input, when
  its text would have to be cut, is no longer sent. It fails as a
  context-length rejection does (`llm_failed`; core metadata keeps the record
  and marks that call's fields failed). This holds for every provider.
- The LLM section-classification call is split into parts that fit
  `LLM_MAX_INPUT_CHARS` and the server's context window. A paper with 80
  unrecognised headings sent them in one 17,332-token prompt, which a
  16,384-token server rejected. The paper-classification, paper-type and
  implicit-section calls are cut to the same limits; the implicit-section call
  read the process settings and missed the caps set for the pipeline's server.
- Prompts that carry several texts now share one input budget between them,
  by need: citation resolution (reference list and citations), research
  integrity (funding, contributions, affiliations and the author list) and
  the paper-type label (title and abstract). Together the texts get
  `LLM_MAX_INPUT_CHARS` and the context window's room; a text shorter than an
  equal share is kept whole, and the rest goes to the longer ones. Before,
  each text was cut to the whole budget on its own (the integrity author list
  not at all), so a long reference list with many citations could still run
  past the window. This applies to every provider, cloud ones included: the
  texts of one prompt are now cut to `LLM_MAX_INPUT_CHARS` (300,000 characters
  by default) in total rather than each, and the paper-type label's title and
  abstract, which were not cut at all, are now cut to it too. Only prompts
  whose texts together run past that limit change.
- Not changed: the experimental single-call core metadata
  (`LLM_MERGED_CORE_METADATA`, off by default) still fails the paper when its
  prompt runs past the window. With `OLLAMA_NUM_PARALLEL` above 1, whether
  Ollama's `/api/ps` reports one slot's context or all slots' has not been
  checked.

## [0.7.4] - 2026-10-23

The reference parser is now v5.1 (UltraBERT-150M), which matches references far better
outside the training domain. Word manuscripts without heading styles, HTML and ePub
files now keep their sections and reference lists. Two defaults also change:
reference-manager files (BibTeX, RIS, CSL-JSON) now hold only what each reference
printed unless you ask for registry values with `--prefer record`, and a resolver call
now waits up to 30 s instead of 10 s. See Changed, and Known issues for Chinese
references.

### Security

- The lock moves to pillow 13.0.0, certifi 2026.10.19, virtualenv 21.14.12 and
  brotli 1.2.1, clearing the advisories that turned the dependency audit red on
  every branch.
  gradio (the `demo` extra) still caps pillow below 13, so a uv override lifts
  the cap in the lock; the demo works on pillow 13.
- The lock moves to filelock 4.2.4 (CVE-2026-112914) and setuptools 84.2.1
  (GHSA-xmj3-9gf7-h52w, Windows only). vllm's setuptools<81 pin keeps 80.10.2
  in the Linux Python 3.12-3.13 lock, under a dated exception in
  `ci/vulnerability-exceptions.toml`.

### Fixed

- A Word manuscript whose headings are Normal paragraphs bolded by hand now
  gets its sections and its reference list (#215). Before, such a .docx (about
  one in four new PsyArXiv preprints is a .docx) was read without a single
  section, so `bib` came out empty with `REF_SECTION_NOT_FOUND` although the
  references were in the file. In a document with fewer than three styled
  headings, a short paragraph that is bold throughout is now a heading; in any document, a
  paragraph reading "References" (or "Reference list", "Literatur", ...) heads
  the list; outline levels count as heading levels; and a list that EndNote,
  Zotero, Mendeley, Citavi or Word generated (its `EndNote Bibliography` or
  `Bibliography` style, or its `ADDIN EN.REFLIST`, `ZOTERO_BIBL`, `Mendeley
  Bibliography` or `BIBLIOGRAPHY` field) is found even under no heading. The
  tables and notes after a generated list are no longer read as references.
  A bold reference entry, a bold table or figure title under its "Table S1"
  label, and the title page above the first "Abstract" or "Introduction"
  (bold or outlined) are not taken for headings, but its labels ("Authors and
  Affiliations", "Corresponding Author", "Highlights", ...) still head their
  parts (#236); an outline level makes a heading only of text that reads as
  one, and a caption in the Title style is body text.
- HTML and ePub text outside a paragraph element is no longer dropped. A page
  whose paragraphs are `<div>`s (as ScienceDirect writes them) failed with
  "HTML input did not contain parseable article content", and a pandoc or
  Quarto page or ePub lost its whole reference list (`<div class="csl-entry">`
  entries); a reference list written as a definition list is read with each
  entry's label. HTML that Word or Google Docs exports from a manuscript with
  hand-bolded headings gets its sections and references as the .docx now
  does, and a chapter's `<title>` in an ePub stays out of the text.
- HTML references headings beyond "References", "Bibliography" and "Works
  cited" ("Literature Cited", "Reference list", "Literaturverzeichnis", ...)
  now type the section as references, so its list is read natively; and a
  page's first heading taken as its missing title no longer turns a
  "References" heading into the title.
- A UTF-8 HTML file without an encoding declaration (no byte-order mark, no
  `<meta charset>`) is now read as UTF-8 instead of windows-1252, which turned
  "Café" into "CafÃ©".
- A paper whose reference list sits under a printed non-English heading
  ("Literatur", "Literaturverzeichnis", "Bibliografia", ...) no longer loses
  the list to a weaker guess. The locator's printed-heading check only knew
  English headings, so a one-row body section the front-role model took for
  the header, or the layout fallback's last unclassified section, could win,
  and the reference segmenters then ran on body text. A printed references
  heading in any language the heading grammar lists now wins; an English
  heading still goes first when both are printed. The German "Quellen"
  compound headings ("Verwendete Literatur", "Literatur und Quellen", ...)
  are recognised too. On EXCITE dev, reference matching F1 rose from 0.773
  to 0.784 (German papers 0.729 to 0.744).
- Setting `LLM_PROVIDER` (or `--llm-provider`) without `LLM_MODEL` now picks
  that provider's default model: `claude-haiku-5-5` for `anthropic`,
  `gpt-5-nano` for `openai`, `llama-3.3-70b-versatile` for `groq` and
  `gpt-oss:20b` for `ollama`, the same models `bibr setup` writes. Before, every
  provider was sent the Gemini default, so a hand-set Anthropic provider (for
  example in a Docker deploy) failed with a 404. An `openai` provider with
  `LLM_BASE_URL` still needs `LLM_MODEL`, since only the server knows its
  model's name.

- A busy bibr-resolver no longer leaves references unmatched. A resolver call
  that gets a busy answer (429/502/503/504), times out or loses its connection
  is now retried up to 3 times with exponential backoff, a timeout only once
  (`BIBR_RESOLVER_RETRIES`, `BIBR_RESOLVER_RETRY_BACKOFF`); before, one 503 was
  a failed search. The health probe still gives up on a resolver that does not
  answer within 10 s. A batch run at GPU speed, with 12 papers in flight each
  sending 8 searches at once, overloaded the resolver this way.
- A meta-science paper's results section on how other studies share data
  ("Data sharing", "Open science practices", "Reproducibility") was copied as
  the paper's own `data_availability` in the default shadow mode, while its
  real statement, "The codebook, data, and analysis code are available in this
  OSF repository: …", was not recognised in any mode (#204). A section typed as
  open data under a heading other than "Data/Code/Materials availability" that
  is longer than a compact statement and never declares where the data are no
  longer beats a declaration elsewhere in the paper, and a declaration whose
  subject lists several items ("The codebook, data, and analysis code are …",
  "The data, code, and materials are …") is now recognised.
- Cloud OCR (`gemini`, `openai`, `anthropic`) stops a paper with an error naming the
  likely cause ("quota probably used up") once 5 regions in a row are still rate-limited
  (429) after their retries. Before, each region spent its retries and then shipped blank,
  so a key out of quota ground through a long paper for up to an hour. Further regions
  fail at once for the next 2 minutes, so the other pages stop too.

### Changed

- The default reference parser is v5.1,
  `scienceverse/bibr-parser-v5-1-ultrabert` (UltraBERT-150M encoder + CRF),
  trained on the reference markup of CC BY / CC0 JATS papers, LinkedBooks and
  the v4.5 gold rows. Against v4.5 it raises reference exact match from 0.42 to
  0.75 on the refsets sealed test and from 0.56 to 0.73 on RenoBench, and edges
  it on the v4.5 gold validation split (entity F1 0.975 vs 0.966). The parser
  repo carries UltraBERT's config, modeling code and tokenizer, so the PyTorch
  runtime loads them from the same pinned commit (`trust_remote_code` only at a
  commit SHA or from a local directory, so `NER_PARSER_REVISION=main` does not
  load it under PyTorch); the ONNX bundle runs no custom code. The encoder now
  comes from the checkpoint (ModernBERT-base for a repo without a
  `config.json`), and `NER_PARSER_ENCODER` / `NER_PARSER_ENCODER_REVISION` (new)
  override it. `NER_PARSER_CKPT=scienceverse/bibr-parser-v4-5-gold` with
  `NER_PARSER_REVISION=ff50a83e7f5b73dcf6f8f973a1a6e3847ec429e6` keeps v4.5.

- Refreshed `uv.lock` to releases at least a week old (as of 2026-10-10):
  transformers 5.17.0, tokenizers 0.23.3, onnxruntime 1.31.0, anthropic
  0.125.0, google-genai 2.29.0, instructor 1.17.0, pydantic 2.14.0, pyarrow
  26.0.0, mlx-lm 0.32.0, vllm-mlx 0.4.1 and the rest of the lock. Held where
  something else pins them: transformers below 5.18 and torch at 2.13.0
  (vLLM 0.31.0 requires both), onnxruntime-gpu at 1.26.0 (the last CUDA 12
  build), the CUDA libraries, openai below 3, and ruff at 0.15.22 (0.17
  reformats Markdown code blocks and adds a lint rule).

- The resolver's defaults are sized for batch runs: every paper in a bibr
  process now shares one cap of 8 resolver requests in flight
  (`BIBR_RESOLVER_MAX_CONCURRENCY`, new; `0` = no cap), one paper's title
  searches run 4 at a time instead of 8 (`BIBR_RESOLVER_SEARCH_CONCURRENCY`),
  and a resolver call waits up to 30 s instead of 10 s
  (`BIBR_RESOLVER_TIMEOUT`).

- Reference-manager files (`to_csl_json()`, `to_bibtex()`, `to_ris()`,
  `write_references()`, `bibr references`, `GET /papers/jobs/{id}/references`
  and the MCP `export_references`/`save_references` tools) now hold only what
  each reference printed by default. Since 0.7.3 a field a reference did not
  print (DOI, pages, journal, date, URL) was filled from its matched Crossref or
  resolver record, and a matched record's author names replaced the printed
  ones; that now needs `prefer="record"` (`--prefer record`,
  `?prefer=record`), and each entry it changes gets a note naming the values
  that came from the record. The JSON export was never affected: matches stay
  in `bib_match` and `bib_check`.

### Known issues

- Chinese references printed without spaces in full-width punctuation
  (GB/T 7714 style) often come out of the v5.1 parser with the authors, title
  and journal all in `title` and no authors, so they match a registry record
  less often than under v4.5. On a held-out set of 11 Chinese papers,
  reference matching F1 fell from 0.94 to 0.71; other languages held or
  improved. These parses pass the source checks, so the optional reference
  review (`REF_LLM_BASE_URL`) does not pick them up either. A fix is planned.
  Until then, `NER_PARSER_CKPT=scienceverse/bibr-parser-v4-5-gold` with
  `NER_PARSER_REVISION=ff50a83e7f5b73dcf6f8f973a1a6e3847ec429e6` keeps v4.5
  for corpora that are mostly Chinese.

## [0.7.3] - 2026-10-15

0.7.2 was never tagged or published to PyPI, so this is the first release with its fixes
too (listed under 0.7.2 below). Two of them changed again here: numind is no longer installed
at all, and setup's cloud consent question, which still defaults to No, now asks about
Anthropic Claude instead of Google Gemini.

### Added

- `LLM_POINTER_OUTPUTS=true` (experimental, off by default) stops the two front-matter calls
  from retyping text that is already in their prompt. The title/keywords call names the
  abstract's first and last eight words, and bibr copies the abstract out of the front matter.
  The authors call writes each affiliation once and gives each author its numbers. The wait
  for core metadata follows the output of the slower call, and on the 27B's answers for 185
  gate192 papers that output would shrink by about a third. On Claude Haiku 5.5 (251 papers)
  the slower call ran 14% faster on average, with accuracy within run-to-run noise. When the
  abstract's words can't be found in the text, when its last words close a sentence the
  paragraph goes on after or lie past the keywords or a box printed after the abstract, when
  authors are given affiliation numbers but no list, or when the answer is cut off or doesn't
  parse, bibr asks for the verbatim answer instead. A stand-in the model writes for an
  affiliation the text does not print ("Affiliation 3") is left empty.
  The merged call, the JSON re-roll and the NuExtract native backend stay verbatim.
- Reference lists for reference managers: `Result.to_csl_json()`,
  `Result.to_bibtex()` and `Result.to_ris()`, and `bibr.write_references()`,
  which writes the references of one or many results to one `.json`
  (CSL-JSON), `.bib` or `.ris` file with cite keys unique across it. Values are
  the printed ones; what a reference does not print (DOI, pages, journal,
  names split into family and given) comes from its Crossref record only when
  the two agree, and `prefer="record"` takes a matched record's values first.
  Printed author lists are split into names (APA, Vancouver, given-first,
  Chicago, particles, suffixes, organizations), never merging two full names
  into one person, with a list that fits no style kept as one name. A note
  names the fields where a reference and its record differ.
  The same lists come from `bibr references results/ -o refs.bib`, from
  `GET /papers/jobs/{id}/references?format=csl-json|bibtex|ris` on bibr serve,
  and from the MCP tools `export_references` and, over stdio,
  `save_references`. The export schema does not change.

### Changed

- An `LLM_BASE_URL` on this machine, a private network or a tailnet (a vLLM, SGLang or
  llama.cpp server bibr did not start) now gets the 600 requests per minute that bibr's own
  local servers get, instead of the 60 that guard a cloud provider's quota. The front-matter
  calls go out together and outnumber the limiter's three slots, so at 60 they waited for each
  other; on the 9 Oct 27B harness that wait was about 30% of the time after parsing. Set
  `LLM_RATE_LIMIT_RPM` to keep a lower limit.
- `bibr setup` recommends a new extraction model by hardware. On Linux with an
  NVIDIA GPU it picks bibr's fine-tuned Qwen3.5-4B (12 GB or more) or Qwen3.5-2B
  (8–11 GB), served by vLLM. On bibr's 252 development papers they pass 216 and
  207 against Qwen3.8-27B's 223, compared with 200 for NuExtract 3. Without a
  suitable GPU the hosted recommendation is Claude Haiku 5.5 (221/252), which
  also does the cloud OCR, so setup needs one Anthropic key. Claude's OCR has
  not been scored on bibr's papers yet. Windows and cards below 8 GB get GGUF
  (llama.cpp) builds of the same two models, which pass 204–218 of the 252
  papers, and Apple Silicon gets their 8-bit MLX builds. An unset
  `LLM_LOCAL_MODEL` now loads the 4B model on every managed runtime. See
  [choosing an extraction model](docs/guides/extraction-models.md).
- The managed llama.cpp LLM server starts with thinking off (`--reasoning off`,
  or `--reasoning-budget 0` on older builds). llama-server's default,
  `--reasoning auto`, turns thinking on for any model whose template supports it.
- The vLLM servers bibr starts get `VLLM_NO_USAGE_STATS=1`, and `bibr demo` sets
  `GRADIO_ANALYTICS_ENABLED=False`, so neither sends usage statistics to its
  maintainers. A value already in your environment wins.

### Fixed

- `bibr setup`'s cloud plan works on a plain install. It configures Claude for OCR and
  metadata, but the anthropic SDK came only with the `batch` extra, so the connection test
  failed and its `pip install anthropic` hint installed a 1.x SDK that bibr refuses. The SDK
  (below 1.0) is now a core dependency.
- `bibr chew` reports a mistyped path, an empty folder or a URL before a missing LLM key,
  instead of asking for a key first. A URL gets a hint to download the paper.
- `bibr doctor` no longer suggests setting a key when the LLM provider's SDK is missing or
  unsupported. The quickstart, README and `bibr setup --help` name Claude Haiku 5.5 as
  setup's cloud option instead of Google Gemini, and README and the docs home link
  [try.bibr.org](https://try.bibr.org).
- On Windows with an NVIDIA GPU, the setup plan says that OCR and the LLM run
  through llama.cpp and gives the `winget install llama.cpp` command. It used
  to say only that local runs can be slow.

### Removed

- NuExtract 3 is no longer offered by `bibr setup` or used as a default; it
  scored below both fine-tuned models. A `.env` that names a NuExtract model in
  `LLM_LOCAL_MODEL` still works.
- bibr no longer installs numind. The experimental
  `LLM_STRUCTURED_BACKEND=nuextract-native` backend needs
  `pip install 'bibr[nuextract]'` and otherwise stops with an error that says so.

## [0.7.2] - 2026-10-14 (not published; included in 0.7.3)

### Fixed

- `LLM_PROVIDER=anthropic` works with Claude Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.1.
  Their API rejects any `temperature`, which bibr sent on every call, so each call failed with a 400.
  Calls to them now carry no temperature and sample at the model's own default. They also
  reject a thinking budget, so `LLM_THINKING_BUDGET` is ignored for them with a warning.
  Requests to every other model are unchanged.
- `LLM_PROVIDER=anthropic` failed every call with anthropic SDK 1.0 or later, which a fresh
  install of the `batch` extra picked up. anthropic 1.0 dropped `temperature` from
  `messages.create`, so calls that sent one raised a `TypeError`. It also moved to httpx2,
  which can't use the timeout bibr sets, so the rest failed as "Connection error.". The
  `batch` extra now installs `anthropic<1`, and with 1.0 or later bibr stops before the first
  call with an error that names the fix. With bibr 0.7.0 or 0.7.1, run
  `pip install "anthropic>=0.40,<1"`.
- A fresh install no longer needs a C compiler. `numind>=0.3,<0.4` let pip and uv pick
  numind 0.3.2, which depends on cdifflib, and cdifflib publishes wheels only for macOS on
  Apple Silicon, so Windows and Linux installs built it from source. numind 0.3.1 also changed
  the template converter's return value, and every `LLM_STRUCTURED_BACKEND=nuextract-native`
  call failed. bibr now requires `numind<0.3.1`, the version CI tests. With bibr 0.7.1 or
  earlier, run `pip install bibr "numind==0.3.0"`.
- `bibr chew --help` says that `--no-llm` also skips reference parsing, `bibr serve --help`
  shows the default host and port, and `bibr doctor` no longer suggests copying an
  `.env.example` that pip and uv installs don't have.

### Changed

- `bibr setup`'s question "Send document-derived content to Google Gemini?" now defaults to
  No, so pressing Enter no longer sends page images and text to Google. Answer `y` to use
  Gemini.

## [0.7.1] - 2026-10-14

### Changed

- The section classifier is retrained on a larger, re-labelled corpus of
  section headings with the same model, input template and labels, and the
  default pin moves to `scienceverse/bibr-section-classifier@cf7c2d85`. On
  bibr's section gold, macro-F1 on the headings the alias lookup sends to the
  model rises from 0.42 to 0.68 for English and from 0.17 to 0.22 for other
  languages. Speed and download size are unchanged. Set
  `ML_SECTION_CLASSIFIER_REVISION=ee1a83db01ce947e3a5eb87dfde7221328f4b207`
  to keep the previous model.

## [0.7.0] - 2026-10-13

### Added

- Fine-tuned Qwen3.5-0.8B reference parsing with the training prompt and fixed
  JSON contract, source-grounded validation, bounded asynchronous requests, and
  aligned NER recovery. Retains completed entries, printed year suffixes,
  note ownership, link-annotation DOI evidence and model-specific usage accounting.
- Automatic bounded NER-to-Qwen review when the dedicated endpoint is configured,
  retaining NER on failed or weaker reviews and exporting routing diagnostics.
  `bibr ref-model download` installs the checksum-pinned trained adapter; a serving
  guide covers the pinned base revision and separate vLLM runtime.


### Added — export schema 12.2 (additive)

The export moves to schema `12.2`, which adds optional receipts; every 12.1
export is still valid input for the 12.x reader.

- With enrichment on, each reference's parsed `volume`, `issue`, `first_page`
  and `last_page` are checked against its matched record (score 0.9 or more)
  at export. A value the parser dropped or misread is replaced by the record's
  value only when the reference string prints that value, so `bib[]` stays what
  the page says; a record that disagrees with a printed value is reported and
  `bib[]` keeps the parsed value. A last page printed abbreviated ("1267–89")
  is kept abbreviated. `extraction.diagnostics.verification[]` records, per
  checked reference, `agree`, `filled`, `corrected` or `disagree` for each
  field, and the fields taken are listed in `extraction.diagnostics.consolidation`.
  On a frozen 120-paper validation snapshot (bibr 0.3.0 with Crossref
  enrichment) this raises reference volume accuracy from 0.617 to 0.826 and
  pages from 0.596 to 0.710, with no reference made worse.
  `CROSSREF_VERIFY=false` turns it off. It runs before `CROSSREF_CONSOLIDATE`.
- References the title searches left unmatched, such as one whose title the
  parser missed, are searched once more in the resolver with the whole
  reference string. A candidate is accepted only when its title, a year within
  one of a printed year, and its first author (or its volume and first page)
  are printed in the string; two different works printed equally well are both
  refused, and a work another reference of the same paper already holds is not
  given out again. On a 119-paper validation set against a live resolver this
  matched 115 of 923 previously unmatched references, and on references that
  were already matched it found the same DOI 98.6% of the time.
  `BIBR_RESOLVER_RAW_SEARCH=false` turns it off.

### Security

- A crafted or crowded PDF no longer holds the PDF lock, and with it every other `bibr serve`
  request, for seconds to minutes. The references-heading check was cubic in the spaces after a
  "References" line (a 3 KB one-page PDF took half a minute), and word-gap repair, margin
  line-number detection and, with `outline_headings` on, bookmark-title matching were quadratic on
  crowded pages. All are now linear with the same results, and only an outline's first 5,000
  bookmarks are read.

- A small crafted DOCX can no longer keep the parser busy for days, fill gigabytes of memory or
  crash it. A cell could claim to span about two billion columns, all of them built; tall vertically
  merged columns took quadratic time and then failed with a `RecursionError`, legitimate tall tables
  included; and an image shown in many places was encoded once per place, so 1 MB could become 412
  MiB. Merges are now resolved in linear time, each image is encoded once, and tables and figures
  are bounded by the limits under Changed.

- A small crafted DOCX can no longer turn one footnote, equation or picture into gigabytes of text,
  or stall the parser on lookups that grew with the square of the file. A note referenced 20,000
  times in 34 KB became 20,000 footnotes and 1 GB of sentences, each scanned for citations; notes,
  links, text boxes and equations nested in their own kind repeated their text once per level (1 MB
  nested 250 deep gave 250 MB); a picture was listed once for every drawing around it; and each
  hyperlink, heading and paragraph style was found by searching the whole document (142 KB of links
  took 53 s, 56 KB of styles 52 s). Each note is now read once, with one reference from each
  paragraph that cites it, a nested element is read as part of the outermost one, and each lookup is
  made once per document.

- A few bytes of HTML, ePub or JATS table markup no longer build millions of cells or gigabytes of
  text. HTML `colspan` and `rowspan` were capped per cell only, and a `rowspan` past the last row
  added a row of copies for every row it reached, so 424 bytes of spans took 10 s and 660 MB; a long
  cell spanning 20 columns down 5,000 empty rows turned 40 KB into 2 GB of `contents`. A JATS table
  padded every row to its widest row with no limit (40 KB took 135 s and 2 GB) and read a nested
  table once for every table around it (100 KB of nesting gave 324 MB). An HTML header repeating one
  name across thousands of columns took time growing with the square of its width in pandas' header
  naming, which bibr now does in linear time with the same names. This affected HTML, ePub, JATS and
  OCR table HTML; the new limits are under Changed. Native HTML and ePub parsing is also no longer
  quadratic in the links of a paragraph or the sections of a paper.

- JATS and ePub XML, and the text clean-ups every input goes through, are now linear on crafted runs
  that took quadratic time, up to half a minute each: a repeated named entity such as `&alpha;`,
  thousands of `ext-link` or `uri` links in one paragraph or MathML formula, a DOI ending in a long
  run of punctuation or `/-/DC1` segments, soft-hyphen marks in OCR and PDF text, hyphenated line
  wraps inside a URL, and a URL ending in thousands of `)`. The output is unchanged.

- Crafted text can no longer stall extraction through patterns that backtracked super-linearly. A
  20,000-character sentence holding a long run of letters (a DNA sequence), many bare "(1)" markers
  or unclosed "[" took citation linking up to minutes; a 3,000-character line could take the
  reference line-stream segmenter or the equation extractor half a minute; and affiliation cleaning
  stalled on long runs of "@.", "," or ".". Every other `bibr serve` request waited too. These scans
  are now linear and find what they found before.

- `bibr serve`: on Starlette versions before 1.x, which bibr still supports, a crafted `Host` header
  such as `x/health?` made any path look like the public `/health` and skip the bearer-token check.
  The auth gate, upload admission and metering now decide on the path the router dispatches, and
  stay correct when the app runs under a root path.

- `bibr serve` no longer sends internal exception text to clients. A stage failure caused by a
  library or internal error (a missing file under `/app/.hf_cache`, a zip or parser error) now
  reads, for example, "Processing failed in layout (layout_failed)" in the 422 body and the job
  error, and the full text goes only to the server log; messages bibr writes itself, and input, LLM
  and upstream errors, are unchanged. When the cause was a service or model the pipeline needs being
  down, the message ends in ": service temporarily unavailable" and the detail carries
  `"outage": true`, so `bibr batch --serve-url` still retries the paper. A file name with a newline
  or another control character, which an MCP `chew_paper` call can send, is logged escaped and can
  no longer forge log lines.

- The secret scrubber for logs and error text now also masks URL passwords whatever characters they
  or the user name hold (`o'brien:secret@…`), a token used as a URL user name, Hugging Face, GitHub
  and AWS access-key-id tokens, quoted entries such as `"api_key": "…"` (any key ending in
  `api_key`, `token`, `secret` or `password`), `x-api-key`, `x-goog-api-key` and `api-key` headers,
  and `client_secret=`, `sig=` and `X-Amz-Signature=` parameters; DOIs, e-mail addresses and
  `?mailto=` are left alone. The `ENRICHMENT_LOOKUP_FAILED` and `RESOLVER_FALLBACK_FAILED` warnings
  quoted the raw error, which could put a `BIBR_RESOLVER_URL` password into the export and the serve
  response; they now name only the error type and HTTP status.

- `bibr doctor` no longer prints the password or `?key=` value of `OCR_BASE_URL`, `LLM_BASE_URL`,
  the Ollama URL or `REDIS_URL`, and when a connection test or test extraction fails, `bibr setup`
  masks every configured key, not only the LLM provider's. The LLM and OCR response caches
  (`CACHE_LLM`, `CACHE_OCR`), which hold the metadata and text of papers that may be unpublished,
  create their directories 0700 and their entries 0600 instead of following the umask; `chmod` or
  remove directories made by earlier versions.

- Managed local model servers are better shut off from other local users. vLLM and llama.cpp servers
  now require a random API key that bibr creates at each launch and passes through the environment.
  `OCR_API_KEY` goes only to an OCR endpoint you configure (`--ocr-url`, `OCR_BASE_URL`), never to a
  server bibr starts or reuses on a managed port. The vllm-mlx server listens on 127.0.0.1 only, and
  servers started with `python -m` no longer import modules from the directory bibr runs in, where a
  stray `json.py` was loaded into the server. How bibr now treats a server already on a managed port
  is under Changed.

- The managed vLLM moves from 0.27.0, which had 20 known advisories (among them PYSEC-2026-3985, a
  `trust_remote_code` bypass to code execution, and PYSEC-2026-3997 and PYSEC-2026-3999, crashes and
  memory corruption from unauthenticated requests), to 0.31.0, in the `vllm` extra and the
  `uv tool run` bootstrap. Serving with 0.31.0 has not yet been tried on a GPU. torch 2.13.0, now
  locked on every platform, fixes CVE-2025-3000, and setuptools 84.0.0 fixes PYSEC-2026-3447
  everywhere except Linux x86_64 on Python 3.12 and 3.13, where vLLM still caps it below 81; that
  flaw only affects building source distributions.

- Release pipeline: a manual container workflow run could publish an unmerged branch or a fork pull
  request head as `latest` or under any version tag, and a tag named `origin/main` defeated the
  release check that a commit is on `main`. Both now publish only commits on `main`, never move a
  published `vX.Y.Z` image, and move `X.Y`, `X` and `latest` only to the newest release in their
  series. Release images no longer read a layer cache that pull requests could write, and the wheel
  may hold only `bibr/` and its own metadata.

### Changed

- `bibr mcp`: `chew_paper`, `load_paper` and `save_paper` now reach only the directories given with
  the new repeatable `--allow-dir` option, by default the directory the server starts in; before, a
  paper the agent read could tell it to extract a private document or overwrite `~/.claude.json`.
  Paths are checked with `~`, `..` and symlinks resolved, and the server warns when its default
  scope is `/` or your home directory. Clients that start the server elsewhere
  (`uv --directory /path/to/bibr`, Claude Desktop) should pass `--allow-dir` for the papers.
  `save_paper` also refuses to write through a symbolic link, and `load_paper` reads only regular
  files of at most 256 MB, so `/dev/zero` or a named pipe can no longer exhaust memory or hang it.

- `chew_url` now always connects directly to the address it validated and ignores `HTTPS_PROXY` and
  `ALL_PROXY`: through a proxy it failed certificate verification on virtually every site, and the
  proxy chose where to connect; custom CA bundles still apply. It refuses compressed responses,
  because a few hundred bytes of stacked gzip expanded to gigabytes before the size cap was checked.
  It also refuses IPv6 forms that reach private IPv4 or are not public unicast (NAT64 around a
  private address, 6to4, Teredo, site-local, ...) and host names with characters no DNS name has (a
  NUL byte slipped past an `arxiv.org` allowlist), and it now downloads internationalised domain
  names. `MCP_CHEW_URL_ENABLED` and `MCP_URL_ALLOWED_HOSTS` apply to `bibr mcp` now, not only to the
  serve endpoint; the tool stays enabled by default.

- `bibr demo --share`, or `bibr demo` on a `--host` that is not a loopback address, now refuses to
  start (exit code 2) without `GRADIO_PASSWORD`. An open demo let anyone who reached it spend the
  operator's LLM quota and, with `--presets`, switch the configuration for every user. Pass the new
  `--allow-unauthenticated` to run it open on purpose.

- `bibr chew` now decides batch mode from the kind of input: a directory, a glob, several inputs or
  a manifest is a batch even when it holds one paper, so `bibr chew papers -o results` with one
  paper writes `results/<name>.json` instead of a file named `results`, and rejects `--paper-id`.
  One file named directly is unchanged. With `-o`, a batch is also refused when one input's sidecar
  would overwrite another's export (`x.pdf` and `x.core.pdf` both write `x.core.json`).
  `bibr.chew()` and `bibr.Chewer` raise `TypeError` when `pages` comes with `start_page` or
  `end_page`; whichever came later used to win silently.

- `bibr batch` writes a `started` line to `outcomes.jsonl` for each paper before its chunk runs, so
  a local run killed outright (the out-of-memory killer, a native crash) no longer makes every
  resume start on the same fatal chunk: an unfinished attempt counts as a crash, runs again alone
  after the others, and waits for `--retry-failed` after three. `bibr batch report` and the tables
  ignore `started` lines; filter them out if you read `outcomes.jsonl` yourself. A run also holds a
  lock on `<out>/.lock`, and a second run on the same `--out` stops at once with exit code 2 instead
  of racing the first. On a filesystem without byte-range locks, Windows shares included, it warns
  that `<out>` cannot be locked and runs without the guard.

- The LLM response cache (`CACHE_LLM`) key now covers the provider, the endpoint (without
  credentials), the call parameters (temperature, output cap, reasoning effort, thinking budget,
  `LLM_INSTRUCTOR_MODE`) and, for `--llm llmster`, `LLM_LLMSTER_MODEL`. Another server serving other
  weights under the same model name, or a changed setting, got answers cached from the old setup.
  Entries written by earlier versions are no longer used, so the first run after upgrading calls the
  model again.

- The OpenAI, Anthropic, Groq and Ollama SDK clients no longer retry on their own: they retried 408,
  409, 429, 5xx and dropped connections twice, out of sight of `LLM_RATE_LIMIT_RPM` and the circuit
  breaker, so one call could become nine requests. Each request is now sent once and given up after
  twice `LLM_TIMEOUT_SECONDS` instead of ten minutes, and bibr's own retry loop retries these
  failures through the rate limiter. A `Retry-After` is honoured up to 60 seconds; `3600` used to
  park the call until the pipeline timeout. With Redis, the shared LLM rate limit now applies per
  provider and model.

- SIGTERM and SIGHUP (`kill`, `docker stop`, `timeout`, a closed terminal or SSH session, an MCP
  host stopping the server) now take the Ctrl-C path in `bibr chew`, `bibr batch` and `bibr mcp`, so
  managed vLLM, llama.cpp and Rapid-MLX servers are shut down instead of being left holding GPU
  memory and their port. `bibr chew` and `bibr mcp` then exit with 128 plus the signal number (143
  for SIGTERM); `bibr mcp` exits as soon as its servers are stopped, even while the MCP host keeps
  its stdin open. `bibr batch` exits 130 wherever the interrupt lands, input discovery and the
  closing table rebuild included, and Ctrl-C there no longer ends in a traceback. Under systemd, add
  `SuccessExitStatus=130 143`. A SIGHUP ignored with `nohup` stays ignored, and `bibr serve` keeps
  its own handling.

- Model settings (`WTPSPLIT_MODEL`, `NER_PARSER_CKPT`, the `*_MODEL_ID` settings) shaped like a
  Hugging Face Hub id, `org/name` or a segmenter short name such as `sat-6l-sm`, are now always
  fetched from the Hub. They were looked up in the working directory first, so running bibr where
  `./sat-6l-sm/` or `./facebookAI/xlm-roberta-base/tokenizer.json` existed loaded those files
  instead of the pinned model. A relative path such as `WTPSPLIT_MODEL=models/sat` is now read as a
  Hub id: write a local model as a path (absolute, or starting with `./`, `../` or `~`). bibr warns,
  naming the fix, when such a directory exists.

- Managed local servers: bibr still reuses a server it did not start that serves the model on a
  managed port, but now logs a warning, since that server receives your documents. A keyed vLLM or
  llama.cpp server bibr cannot authenticate to, usually another bibr process's, is refused with
  instructions to stop it or pick a free port; two pipelines in one Python process still share the
  server the first one started. The Rapid-MLX OCR backends now refuse a server already running on
  their port, and `paddle-mlx-vlm` refuses a Rapid-MLX or vllm-mlx server there: bibr cannot restart
  a server it did not start, so the vision-cache leak went unrelieved and OCR failed quietly after
  about 100 regions. Set `OCR_RAPID_MLX_RECYCLE_AFTER=0` to reuse such a server without restarts.

- Docker Compose: the bundled OCR server (`bibr-ocr`) accepted unauthenticated requests on every
  interface. When `OCR_API_KEY` is set it now requires that key as a bearer token, and Compose
  passes the same key to `bibr-serve`; `/health` stays open, and without a key nothing changes. A
  split deployment needs the same `OCR_API_KEY` on both hosts (see the deployment guide).

- Presets: `bibr preset save`, and the preset `bibr setup` offers to save, leave out and name URL
  settings that carry a password or `?key=` (`REDIS_URL`, `LLM_BASE_URL`, ...); preset files are
  created readable only by their owner; and `show`, `diff` and `use` mask such credentials.
  `bibr preset use` names the `*_URL`, `*_ARGS` and `*_EXECUTABLE` settings it changed, since a
  preset from someone else could silently send your API keys to another server or change what bibr
  launches. A preset whose setting names are not plain environment-variable names (a crafted
  `"LLM_BASE_URL "`) is refused, and `show`, `diff`, `use` and `list` print names and values
  literally. Numbers, lists and booleans in a hand-edited preset still apply and show.

- The configuration tools follow `BIBR_DISABLE_DOTENV` and an empty `BIBR_ENV_FILE`:
  `bibr config show --sources` and `bibr config path` no longer report a `.env` the run ignores, and
  `bibr config set`, `bibr preset save/use/deactivate/diff` and `bibr setup` refuse, naming the
  variable, instead of writing a file nothing reads. `bibr setup` writes the `.env` bibr reads (the
  last file `BIBR_ENV_FILE` lists, else `./.env`) instead of always `./.env`, and stops before
  asking anything when that file's folder does not exist.

- New limits on untrusted input (see the architecture guide). DOCX: a cell spans at most 1,000 grid
  columns; a table of more than 1,000,000 grid cells (rows × widest row, plus 100 per column), or
  one that takes the document past 4,000,000 grid cells or 64 MiB of table HTML, is dropped with a
  `DOCX_TABLE_DROPPED` warning and its caption kept in the body text. Table HTML is counted as
  rendered, with escapes, cell markup, merged cells repeated and wide characters at their byte
  width. Figures carry at most 128 MiB of image data (`DOCX_FIGURE_IMAGES_OMITTED`), and pictures
  past the first 1,000 are dropped (`DOCX_FIGURES_DROPPED`). HTML over 48 MiB now fails validation
  as `invalid_input` (a 4xx from `bibr serve`); the parse limit never applied to `bibr chew` or
  `bibr serve` input.

- HTML tables (HTML and ePub input, and the table HTML that OCR returns): a `rowspan` past the last
  row now ends there, as a browser draws it, instead of adding rows of copies to `contents`; a
  `colspan` ends at twice the widest row of cells plus 20 columns (a `colspan="100"` footnote row
  under five columns gives 30); a table too large even so gets no `contents` (see the table limits
  below); and more than 100 header rows are read as data rows. This mostly affects OCR tables, where
  an overlong span is a common recognition error.

- HTML, ePub and JATS tables now have size limits, measured as DOCX tables are, as the table HTML
  renders (escaped text and cell markup in every cell, a spanned cell's text once for every cell it
  covers, wide characters at their byte width): a table may render to at most 16 MiB, which also
  applies to the table HTML that OCR returns, and the tables of one document, an ePub's chapters
  counting as one, to 64 MiB and 4,000,000 cells together. JATS tables also follow the HTML rule of
  at most 20 cells for each cell and row they have, plus 1,000. A table past these limits gets no
  `contents`; it keeps its caption and markup when the caption labels it (in JATS, when it has a
  label or caption) and is dropped otherwise, and a new `TABLE_CONTENTS_OMITTED` warning counts it.
  In JATS, a table nested in another is now read once: its rows follow the row holding it, and its
  text is no longer repeated in the cell around it.

- `bibr serve`: `PIPELINE_TIMEOUT` now bounds the whole extraction request, including waits for a
  `PIPELINE_MAX_INFLIGHT_REQUESTS` slot or for an identical extraction in this process or another
  replica, which let a request run about three times the timeout; on a busy server a long wait can
  now end in a 504 where it used to finish late. `/ready` reuses one round of OCR, Redis and
  job-store checks for 2 seconds. Responses are gzipped at level 6 instead of 9, about 2.5 times
  faster for about 2% more bytes. The serve MCP endpoint keeps the papers of at most 64 sessions and
  256 MiB of exports across the server, dropping the least recently used; a dropped paper answers
  "unknown paper_id" and can be chewed again.

- The `torch` extra now requires torch 2.13 or later, whose Apple Silicon wheels need macOS 14 or
  later. With vLLM 0.31.0, the lock installs huggingface-hub 1.33.0 instead of 1.16.1 on Linux
  x86_64 with Python 3.11 to 3.13, with or without the `vllm` extra.

### Added

- GitHub issue forms for wrong extractions and for crash or install problems;
  the tester guide links to them.

- A scan path, off by default. It classes each inspected page as born-digital, born-digital with
  a broken text layer, or a scan. `PIPELINE_SCAN_ARTICLE_SPLIT=true` drops the regions of
  neighbouring articles from scanned pages before parsing, so the previous or next article's
  references no longer leak into the reference list (#146). `OCR_CONSENSUS_BACKEND` reads the text
  regions of scanned pages with a second recognizer and escalates the regions where the two
  disagree most, to `OCR_ESCALATION_BACKEND` when one is set (`OCR_RECOGNIZERS_DISAGREE`).

- An optional document layer (`pipeline.document_layer`, environment variable
  `PIPELINE_DOCUMENT_LAYER`; off by default) keeps what the PDF itself says about each
  page, so later stages can use it as evidence: text spans and lines with their fonts,
  effective sizes and superscripts, the page furniture the strip removes (line numbers,
  watermarks) with ids, the text source chosen for each page, and a block for every
  layout region. Pages that fail to read stay in the layer with their error. Nothing
  reads the layer yet, so exports do not change.
- The document layer also keeps what the PDF declares about its structure: each link
  annotation with where it points (a page and position, or an address outside the
  document) and what it points at (a bibliography entry, a float, a section, a footnote
  or an equation), the structure tree of a tagged PDF joined to the text it holds, the
  outline with a verdict on whether it is a usable heading tree, and the page labels.
  Nothing reads them yet, so exports do not change.
- `bibr serve`: `POST /papers/extract` and `POST /papers/jobs` accept
  `include_region_meta`, so `extraction.text_regions` (the page, box, font and region
  type of each text row, which a viewer needs to highlight a sentence on the source PDF)
  is available over HTTP too, not only from Python and `bibr chew --region-meta`. It is
  off by default, and results with it are cached apart from results without it. Before,
  the field was ignored like any unknown one. `bibr batch` with a serve URL forwards
  `--region-meta` instead of warning that the serve ignores it.

- When `bibr serve` fails a paper because a service or model it needs was down (an OCR server that
  refused or dropped the connection, a layout model or LLM server that could not start), the 422
  body and the job error carry `"outage": true`, and library callers can read
  `ProcessingError.outage`. `bibr batch --serve-url` reads the field and, like the local executor,
  retries the paper and runs it again on resume; a layout model that could not start used to be
  recorded as a permanent `layout_failed`.

### Fixed

- Corresponding authors whose address sits in a footnote are now found without the
  LLM. An Elsevier-style footnote ("E-mail address: x@y.org (J.K. Okafor)", with several
  pairs separated by commas or semicolons) is read from the whole paper, not only the
  front-matter block, and each address is attached to the one author whose surname and
  initials fit and who has no address yet; two fitting authors, or none, attach nothing. The author is also marked
  corresponding only when a "Corresponding author" or "Correspondence" phrase opens the
  sentence or one of the three before it, the phrase is plural or the footnote prints a
  single pair, and no other author is already flagged. No prompt or LLM input changes.
- Section levels and parents follow the paper's numbering and the order of
  its headings: "3 Results" is a top-level section, "3.2" sits under "3",
  Roman-numbered and "Chapter N" parts are recognised, and a subsection stays
  in the part where it is printed instead of folding back under an earlier
  heading of the same type ("2.1" under "2 Study 1", never under another
  part). Back matter after the body sits at the top level, statements
  printed under "Declarations" are its subsections, headings set in
  capitals at two levels nest, and a general discussion after "Part 1" /
  "Part 2" is not inside the last part (#119).
- Subsections take the type of the numbered or named part they are printed
  in (untyped subsections of an untyped "Study 1" scope follow the sibling
  printed before them; a results or discussion guess under an introduction
  or methods part keeps its type), the
  introduction guesses in the body of a review or commentary with no methods
  or results heading are typed discussion (setting
  `PIPELINE_NON_IMRAD_BODY_AS_DISCUSSION`, on by default; not for systematic
  or scoping reviews and meta-analyses), and body headings are no longer
  typed as the paper title: the title-typed heading that matches the
  extracted title best keeps that type (a short title included) and a
  masthead before it loses it (#120).
- Declaration blocks ("Declarations", "Contributors", "Consent for
  publication", "Availability of data and materials") and box headings
  ("Research in context", "Clinical Perspective", "What this study adds") get
  the right type or none, conclusions-and-outlook headings are typed
  discussion instead of endnotes, and non-English headings such as
  "Riassunto", "Bibliografia" and "Literatuur" are recognised (#121).
- Cover-sheet labels ("Posted Date", "Word count", "Running title",
  "Manuscript Number", "Corresponding author") no longer become typed
  sections, and section headings lose watermark letters (a trailing letter
  only under a heading in capitals), gutter line numbers,
  overprinted repeats and letter spacing ("A B S T R A C T") (#123).
- A paper no longer exports two references sections when its references
  heading is not in English or a back-matter block sits before the reference
  list, and the implicit introduction stops at the next printed heading
  instead of swallowing a case report (#124, #108).
- A reference list printed under a singular "Reference" heading is parsed again when
  a supplement later prints its own "References": the empty layout region that opens
  each later page of the list starts the References section instead of being read as
  text of the "Reference" section, which left only the supplement's references.
- A release tag with a pre-release version (`v0.7.0rc1`) becomes a GitHub pre-release
  and is never marked Latest. PyPI already hides pre-releases from unpinned installs,
  so `pip install bibr` keeps resolving to the last final release. A pre-release
  publishes no container image: the container channel takes only `X.Y.Z`, so the
  release now skips it instead of failing there after the PyPI upload.
- A structured abstract whose "Background", "Methods", "Results" and
  "Conclusions" subheadings are printed as separate rows keeps all its parts
  (#125).
- Affiliations no longer gain fake rows from a ";" printed inside one affiliation
  ("..., Cambridge, MA, USA; Basel, Switzerland" stays one affiliation, and a
  list's "; and" no longer becomes an affiliation called "and"). Affiliation
  text loses line breaks, printed markers, e-mail and telephone tails, the
  "Full list of author information is available ..." pointer and trailing
  punctuation, and one institution no longer appears twice because of spacing,
  punctuation, accent or "&"/"and" differences (#114).
- An affiliation whose institution is printed nowhere in the paper is no longer
  exported. When the affiliations were outside the text the model saw, it could
  fill them in from general knowledge (a university the paper never names);
  such a part is now dropped, an unprinted institution added to a printed one is
  removed, and a `VAL_AFFILIATION_UNGROUNDED` warning lists what was dropped
  (#115). Common abbreviations ("Dept.", "Univ.", "Inst.", ...) count as
  printed in either form.
- Numbered affiliations are matched for authors whose byline prints symbols,
  degrees or a stray comma before the number ("Name#*1", "Name MSci1,2",
  "Name ,1,2,3"), whose name the model wrote without a printed period, or whose
  name has an abbreviated part ("Kristen St. John", "J.-P. Martin"), and
  affiliation lists printed at the end of the article (BMC, Springer) are read
  for the numbers page 1 does not define, when the list was filed under
  acknowledgments, funding, competing interests, ethics or data availability
  rather than author information and each line opens with its number (#116).
  Contact details ("Correspondence: Jane Doe ,2 Main Street",
  "jane.doe2@...") are never read as a byline marker.
- A byline's group tail that the model returned as a person ("..., for the
  ABC/1234 Study Collaborators" as a person named "ABC/1234") becomes a
  group author named as printed, and a group the model returned correctly
  as an organisation is no longer dropped when its name ends in
  "Collaborators", "Contributors" or "Trialists" (#118).
- A numbered affiliation list whose markers are glued to the institution
  ("1 Institute of ..., 2University of ..., 3Example Tech") no longer gives
  every author the first institution plus the rest of the line; each glued
  number now ends the previous definition, and a definition that still runs
  into another one is not used (#107).
- Affiliations printed as a first-page footnote now reach the model that reads
  the authors, as a labelled block after the author context (copyright,
  publication-history, licence and correspondence footnotes excluded, at most
  2,000 characters). Papers whose only affiliation list was such a footnote
  came back with every affiliation empty (#117).
- Diagonal watermarks ("For Review Only", review disclaimers, "RETRACTED",
  "ARTICLE IN PRESS") no longer leak stray letters into abstracts, headings,
  statements, author lines and references, no longer inflate region font
  sizes, and no longer make the text layer break lines inside words
  ("Buyer -Supplier"). Large off-axis text is removed before the PDF's text
  layer is read; the removed strings are kept in the page inspection (#111).
- Word spaces that went missing ("arterialand", "SeeOnline/Comment") and line
  breaks inserted in the middle of a line ("Buyer -Supplier", a break before
  ", are") when a PDF draws each glyph or word group as its own object are
  repaired from the glyph positions. Printed spaces and line breaks,
  superscripts and letter-spaced headings are left as they are, and no space
  is put into a URL, DOI or e-mail address (#142).
- A heading in the middle of a later page that the layout model labels as a
  document title, such as a sidebar or box heading ("When No Default Is Your
  Best Option"), is no longer dropped as a running head, so the sidebar no
  longer merges into the section around it. A later-page title in the top or
  bottom margin, one repeated on other pages, a copyright line, the title
  printed again behind a cover sheet and a title that heads its own abstract,
  keywords or byline (the title in a second language) are still dropped, so
  such a title does not open a second front-matter record (part of #122).
- A preprint banner longer than 200 characters that repeats in the top or
  bottom margin of several pages, such as the medRxiv rights, licence and DOI
  lines, is now dropped as page furniture. Copies the layout model labelled
  as text used to land in the body, the figure legends and the references
  (#112).
- Line numbers printed in the margin of a submitted manuscript no longer end
  up in headings, paragraphs and references ("38 References", "668
  References"). A rising column of bare numbers in the outer margin, aligned
  on one edge and set one per text line, is removed before the PDF's text
  layer is read when the document numbers its lines on at least two pages
  and on 40% of its pages with text. Numbered reference lists, numbers set
  against their text, such as row ids, and a numbered list or table on a few
  pages of a longer document are kept (#113).
- Accented letters that a PDF draws as a letter plus a separate spacing
  accent no longer come out split in names, titles and references
  ("Bas¸kaya", "Brˇci´c", "Ca´rcel"). An accent set over or under a
  neighbouring letter in the PDF's text layer is now composed with it
  ("Başkaya", "Brčić", "Cárcel", "Peña", "Côté"); an accent between two
  letters, typed for an apostrophe, is left as it is (part of #138).
- A figure or table caption is no longer lost when a figure or table on the
  previous page scores higher for it: captions are matched only to figures and
  tables on their own page, which is the only match the parser ever kept (#133).
- A multi-panel figure is exported as one figure instead of one object per
  panel: panel boxes inside a whole-figure box are dropped as duplicates, the
  panels printed around one numbered caption are grouped under it, and panel
  letters inside the group no longer take the figure's caption. Figures printed
  with their own captions side by side or stacked stay separate, and a badge or
  icon on a page without captions no longer shifts the figure numbers captions
  are matched by. Figures with their captions printed above them keep their own
  captions, a Scheme or Box beside a figure keeps its own float, and printed
  figure numbers are compared with each page's offset, so a figure the paper
  does not number no longer swaps the captions of the figures after it (#132).
- A caption the layout split in two (a two-column caption under a full-width
  figure, or a bare "FIGURE 1" label above its title line) is joined, so its
  second half no longer ends up in the body text or the footnotes (#134).
- A table that continues at the top of the next page, or in a second block
  directly under the first, without repeating its caption is merged into the
  captioned table instead of being exported as a separate uncaptioned table (#135).
- Small caption fixes: a full "Table 1: …" caption the layout read as a note
  now captions its table; "Sup. Fig. NAME", "Sup. Table 1" and "Fig.2" are
  read as labels; a caption that opens with "Table" never captions a figure;
  and licence or open-access icons on later pages are no longer exported as
  figures (#136).
- Funding, conflict-of-interest, ethics and data-availability statements no
  longer keep raw PDF line breaks, and they end where the statement ends: a
  following thanks sentence, the next label ("Grant information:",
  "Copyright: ©"), a licence block or a preprint sidebar is no longer appended,
  a statement section that holds only a licence is no longer exported, and a
  long chapter typed as a statement section (a thesis's "Ethical Procedures")
  is no longer copied whole. A sentence that only mentions copyright, a
  licence or a publisher ("Due to copyright restrictions, the stimuli cannot
  be shared.") is kept whole. A phrase split by a line break ("supported
  by") is now found. (#127)
- Prose that only mentions a statement topic is no longer exported as the
  statement: "supported by" followed only by an acronym ("supported by the
  base AR model") is not funding, a sentence about avoiding conflicts of
  interest is not a conflict-of-interest declaration, informed consent named
  as a topic is not an ethics statement, "financial support" or "data
  availability" inside a sentence about something else is not a statement,
  and a "Role of the funding source"
  section, an essay section titled like ethics ("Time Discounting: An Ethical
  Problem") or an AI-tool disclosure is no longer copied into the funding or
  ethics statement. (#128)
- The structured funder list (`funding[]`) is now parsed from the exported
  funding statement. It was parsed from different text, so it was often empty
  while the statement named a funder, or listed funders from another
  paragraph. (#130)
- A labelled statement printed after the reference list ("Conflict of
  interest statement: …" on the last page) is now found, and a one-line
  statement that the layout model merged into its heading ("Disclosure and
  competing interests statement The authors declare no competing interests.")
  is recovered from the heading. (#129)
- A statement joined from several sections now keeps each section's heading
  ("Materials availability: Not applicable."), so parts such as "Not
  applicable." keep their meaning, and a section under a standard statement
  heading ("Ethics approval and consent to participate") is exported even
  when the section model typed it as something else, such as an endnote.
  (#131)
- Exports no longer carry a `VAL_STATEMENT_SUSPECT` warning. It compared
  two internal statement resolvers, said nothing about the paper, and fired on
  many papers; it is now a debug log message. (#146)
- References in the F1000Research / Open Research style ("Surname AB: Title")
  and entries with hyphenated initials ("Barabási A-L") are recognised as
  separate entries, so consecutive single-author entries no longer merge
  into one (#137).
- An IEEE-style "[n]" entry glued to the one before it is split off again,
  and splitting a merged reference no longer creates a second copy of an
  entry that was already extracted on its own (#137).
- Reference fields are cleaner: the last author keeps a single initial
  ("Newnham M", not "Newnham"), a colon closing the author list is dropped,
  a title no longer ends in its closing quote, a short quoted title right
  after the authors is kept as the title, "Surname, I. et al." tagged as a
  title becomes the authors, and a list number before a name particle
  ("11 van Nieuwenhuizen D") stays out of the authors (#138).
- A bibliography entry no longer carries the paper's own DOI, which a
  repeated preprint banner or a "cite this article" line inside the
  reference list used to attach to it (#139).
- On a PDF whose text layer was read but whose References header was not
  recognised (a line-numbered manuscript's "668 References"), the reference
  segmentation warning now says that, instead of calling the PDF a DOCX or
  non-native input (#140).
- On a watermarked review copy, a reference entry is no longer extracted
  twice when a few words of the diagonal stamp land in the entry's own
  layout box (#140).
- When a paper's notes stand in for its reference list, a single-author
  note in the old Nature/Science style ("Surname, I. Journal 81, 286-300
  (1981).") is now kept as a reference (#146).
- The DOI is no longer left empty when the article's own citation block names it a few
  sentences after "How to cite this article" (version 2 and later of F1000-family
  articles, which also print the version 1 DOI), when a "Citation:" line in the front
  matter names it, or
  when the first page prints it next to a linked article's DOI while the running footer
  repeats only the article's own (#141).
- The abstract no longer keeps the printed line breaks of the PDF when the model copies
  them (the default model often does): a line break inside a paragraph becomes one
  space, while a blank line between paragraphs and a break before a list item stay
  (#144).
- `VAL_ABSTRACT_MISSING` no longer warns on an essay or commentary that prints no
  abstract when the model found none and the only abstract section is the layout's
  unlabelled opening column (#144).
- An article-type kicker printed above the title ("Retraction", "ARTICLES", "Original
  Article") is no longer taken as the title when the layout labels both as the title:
  the title that follows it is used (#143).
- A title that starts with "A " ("A genetic pathway for …") is no longer re-typed as a
  lettered appendix when page 1 opens with the end of the previous article and its
  reference list; the paper's byline and front matter stayed out of the extraction
  (#143).
- Keywords printed as first-page footnotes (a "Key words" label over one keyword per
  line, as in some Elsevier journals) now reach the title and keywords call; before,
  footnote rows never joined the front matter and the keywords came back empty (#144).
- `bibr serve`: a client that gives up on a job can now cancel it. `DELETE
  /papers/jobs/{id}` fails a job that is still queued (`error_code`
  `job_cancelled`), frees its place under `JOBS_MAX_ACTIVE` and deletes its
  upload; a job that is already running answers `409` for now (#145).
- `bibr serve`: with `JOBS_DEDUPE_INFLIGHT=true`, uploading the same file under
  the same name with the same options while that paper is still queued or running returns the
  existing job instead of running the paper twice. Off by default, because every
  caller of a serve shares one API key (#145).
- The harvester now reads a bare corresponding marker. A star (`*`, `∗`, `⁎`, a LaTeX `^{*}`
  or an envelope) directly before an address, or before an "E-mail:" label and an address, marks
  the author who already holds that address as corresponding (the "* E-mail: x@y.org" footnote
  line); a list of addresses after one star marks each owner. This reading only flags: it never
  assigns, moves or replaces an address. A star that follows author names in the byline must
  follow this author too, a flag is not added next to a different flagged author, and a paper of
  three or more authors never ends with all of them flagged. A star that is only the first of a
  footnote-symbol series (another of `†`, `‡`, `§`, `¶`, `‖` directly before an address) is not read,
  nor is a list that another address follows in the same sentence (a parenthetical that is not
  initials cut it short), nor an owner whose address spells a different author's name and not
  their own. Equal-contribution stars, other symbols and prose that merely contains
  "corresponding" are not read.

- `bibr batch` no longer mixes up files. A different file with the same name, or the same name in
  another case on macOS and Windows, was taken as already done (the second of two directories
  sharing an `--out` had its same-named papers skipped), and a processed paper whose path was
  spelled differently (another working directory, absolute, a manifest's `..`) ran again under a new
  id. An id recorded for other bytes is never reused, and Windows device names (`CON`, `nul.tar`),
  NFC/NFD twins and ids over 200 bytes (which stopped the run with "File name too long") get a hash
  suffix. An export that cannot be written fails only its paper (`output_write_failed`, retried like
  a crash), and `tables/` is rebuilt only when the successful exports changed.

- `bibr batch --serve-url` cancels (`DELETE /papers/jobs/{id}`) the serve jobs it gives up on; they
  still ran, paying for OCR and LLM work nobody fetched and holding `JOBS_MAX_ACTIVE` slots, so the
  next run got 429s. A result that expired on the serve before it was fetched is resubmitted
  (`job_lost`) instead of failed as `http_404`, and an export the lenient schema reader rejects is
  recorded as `invalid_remote_export` instead of being written as a success that broke every later
  rebuild of `tables/`.

- `bibr tables` works on a `bibr chew -o` directory and on `results/*.json`: it leaves out the
  `x.core.json`, receipt, enrichment and `_quarantine/` files `bibr chew` writes beside an export,
  and skips and lists JSON that is not an export of the current schema major instead of aborting.
  `bibr chew` and `bibr tables` print names, paths and errors literally (`Smith [draft].pdf` printed
  as `Smith .pdf`). `bibr chew --dry-run` exits 1 when `-o` cannot be written. A required classifier
  that fails to load is reported as an outage, so a resumed `bibr batch` runs those papers again,
  and later chunks fail before spending OCR.

- `bibr setup` names the settings it writes that your shell exports with another value, including
  aliases such as `GEMINI_API_KEY` for `GOOGLE_API_KEY`. `bibr config set` on a symlinked `.env`
  writes through the link. `bibr preset list` and `deactivate` recognise
  `export BIBR_ACTIVE_PRESET=...`, and `bibr setup` and `bibr demo --presets` use
  `BIBR_PRESETS_DIR`. The demo's "(current .env)" preset choice restores the original pipeline
  instead of leaving uploads on the preset's backend, and a bad `--log-level` or
  `DEMO_MAX_FILE_SIZE_MB` stops the demo with a clear message instead of a traceback or a zero
  upload limit.

- `bibr mcp` starts without LLM credentials, so saved exports can be loaded and queried
  (`chew_paper` and `chew_url` report the failed check), `load_paper` no longer fails internally on
  an export whose `extraction` is not an object, and a re-chewed paper, also under the serve
  endpoint's `MCP_MAX_PAPERS_PER_SESSION`, counts as recent instead of being evicted next.

- DOCX: text in inline content controls, simple fields, smart tags, custom XML elements and moved-to
  text is no longer dropped, so citations inserted with Word's citation tool or Mendeley Cite
  ("(Smith, 2020)") stay in their sentence, and equations and hyperlink URLs inside such elements
  are kept. Headings, captions and table cells read this text too: a title in a content control was
  lost with its section, and a caption numbered by a SEQ field read "Table : Results".

- HTML and ePub files reported as corrupted are now read: UTF-16 HTML with a byte-order mark (Word's
  "Save as Unicode"), HTML with more than 4 KB before its first element, and markup nested about
  1,000 levels deep or full of unclosed `<span>`s, which hit Python's recursion limit as
  `parse_failed`. ePub chapters in UTF-16, or in an encoding their XML declaration names, are no
  longer decoded as UTF-8, which lost their non-ASCII text, and a span written with more than 4,300
  digits no longer drops its table.

- A broken ToUnicode map in a born-digital PDF (a code above U+10FFFF) no longer sends the page to
  OCR: the native text is now filled before fonts are sampled, so such a failure only leaves that
  page's regions without font metadata. Reference lines from the text layer keep characters beyond
  the Basic Multilingual Plane, such as mathematical italics.

- A paper no longer fails on Turkish dotted or dotless i ("Hacettepe Unıversity", "UNİVERSİTY"), the
  long s ("ſcience"), a "CORRECTİON:" title or a date such as "12 APRİL 2020", which marked core
  metadata as failed after the LLM call; they are read like their ASCII spelling. Nor does the parse
  stop on a layout box with fewer than four coordinates (malformed OCR JSON, a damaged cache entry)
  next to a bare "Table N" label or a split title, or on a DOCX table whose vertically merged cell
  has nothing above it or whose column span is not a number.

- References: a page printed with a superscript or circled digit ("4²", "①") no longer crashes the
  page-range expansion and marks the whole reference list incomplete, and if cleaning one
  reference's fields ever raises, only that reference is affected (`REF_PARSE_FINALIZE_FAILED`). A
  reference is no longer marked in press because its title or publisher contains "in press" or
  "forthcoming" ("Penguin Press"), which also cost it its year and its in-text matches; the status
  must stand on its own. The segmenter no longer reads "×" as a capital or "÷" as a lower-case
  letter, and reads only standard Roman numerals, so "IIX" or "CIVIL." opening a line is not an
  entry number.

- A DOI resolver host printed in capitals ("Article DOI: HTTPS://DOI.ORG/…") no longer hides the
  label in front of it, so the DOI is again treated as the article's own. Corresponding-author
  e-mail matching folds accents, spells out æ, œ, ð and þ, and accepts addresses that spell umlauts,
  ø and å out ("Müller" and `t.mueller@…`). "Šimić" used to shrink to "imi", so an unrelated
  `jimiller@…` could be attached to that author and block the real address.

- The `start` and `end` of each candidate in `extraction.diagnostics.citation_linking` now index the
  exported `text[].text`, as the schema says, instead of the text before superscript markers were
  removed and the text was cleaned. A citation the exported sentence no longer prints gets an empty
  span where it stood, a `flattened-superscript` candidate never lands on the same digits inside
  another citation, and a citation printed again later in its sentence keeps its own print.

- Calling `bibr.chew()` from several threads, or running two `Chewer`s at once, no longer breaks
  Crossref enrichment. Each switch between event loops closed the other thread's connection
  mid-request ("the client has been closed"), and the shared circuit breaker could get stuck testing
  recovery and spin at 100% CPU; each loop now has its own connection while sharing one rate limit
  and breaker. A malformed ROR answer counts as no match instead of marking enrichment partial and
  holding the export back, and a huge ROR `Retry-After` is capped at 5 minutes instead of turning
  ROR off until restart.

- A Redis outage no longer slows down or lifts the shared rate limits: every Crossref and LLM
  request spent two seconds (up to 17 s) retrying a Redis that was down and then ran unlimited. Each
  process now enforces the limit itself, logs one warning and retries Redis every 30 seconds, and
  the shared limit uses the Redis server's clock. An LLM provider SDK's 4xx error no longer counts
  as an outage: five context-length 400s from one oversized paper opened the shared LLM breaker and
  failed every paper in flight as "LLM unreachable".

- `LLM_PROVIDER=anthropic`: calls without a task cap (`REF_SEG_STRATEGY=llm`, merged core metadata)
  failed by asking for 65,536 output tokens without streaming; a call is now capped at 16,384 (8,192
  for Claude Opus 4 and 4.1), with a warning when `LLM_THINKING_BUDGET` leaves no room for the
  answer and thinking is turned off. Anthropic `input_tokens` and `total_tokens` now include
  prompt-cache reads and writes. The local JSON repair no longer turns raw LaTeX such as `\theta`,
  `\frac` or `\nu` into control characters.

- With a local vLLM LLM and Paddle OCR on one GPU, every chunk after the first tried to start the
  PaddleOCR-VL vLLM server while the LLM server held its memory, so OCR silently fell back to GLM
  (or `--ocr paddle-vllm` failed every later file); bibr now stops one server before starting the
  other, which also lets the LLM server start under `--memory keep_all`. `--device cpu` keeps the
  ONNX models off CoreML, which may compute in FP16, and `device="cuda:1"` uses that GPU instead of
  GPU 0. Full Hub ids of segmenter repos without a tokenizer (`segment-any-text/sat-3l-sm`) load.
  References past the NER parser's 256-token window, which silently lost their pages, DOI or URL,
  are counted in a `REF_PARSE_TRUNCATED` warning.

- Ctrl-C or a pipeline teardown during a Rapid-MLX OCR server restart could leave a
  `rapid-mlx serve` running after bibr exited, holding memory and port 8772. Worker processes of a
  vLLM, MLX-VLM, Rapid-MLX or llama.cpp server that exits during startup, such as vLLM's engine
  holding GPU memory, are now killed. A Rapid-MLX server keeps one log file per run instead of one
  per restart, and with `--llm llmster` a model whose `lms load` timed out is unloaded on shutdown.

- `bibr serve`: encoding and compressing a large result for `POST /papers/extract`, a finishing job
  or `GET /papers/jobs/{id}/result` no longer stalls the event loop; with a 21 MB export, every
  other upload, poll and `/ready` probe waited up to a second. A page or text that makes the layout
  or segmenter model fail now fails only its own request, not every request in its GPU batch. A
  non-ASCII `AUTH_API_KEY` works for clients that send it as UTF-8 (curl), and up to 16 unknown text
  fields next to every documented option no longer give `400 Invalid multipart body`.

- `bibr serve` jobs no longer stay `running` while holding a `JOBS_MAX_ACTIVE` slot. With
  `JOBS_STORE=redis`, a Redis blip as a job finished lost its result and left it `running` for 24
  hours: the outcome is now retried for up to a minute, and each queued or running job carries a
  one-minute lease its replica renews, so the next upload to any replica fails the job of a replica
  that crashed or lost Redis with 503 `job_lost` (jobs of replicas without leases keep the 24-hour
  TTL). Shutdown no longer leaves a job that was being claimed or recorded unfinished, a result too
  deep to render or a job-worker error fails its job with 500, and cancelled jobs leave the
  in-memory queue at once.

- Long documents are processed faster, with the same results: citation linking (17 s for 8,000
  sentences), splitting merged reference strings (2,000 references took 45 s), tracing where each
  DOI came from (a 10,000-character footnote took up to two minutes), splitting long footnotes into
  citations (each hand-over is now judged by the 1,000 characters after it, so longer commentary
  before a citation is no longer pulled in), and matching captions, now scored only against figures
  and tables on nearby pages (2,000 captions: from 25 s to 0.3 s; a caption with nothing within
  reach is still slow).

- The GPU serve image installed `onnxruntime-gpu` 1.28.0, a CUDA 13 build, on its CUDA 12 base
  instead of the locked 1.26.0, and a floating `uv:latest` re-resolved a stale lock. It now installs
  the locked wheels with a pinned uv and fails on a stale lock.

- A picture in a DOCX text box was listed once for every drawing around it, so it could be exported
  as several figures.

## [0.6.0] - 2026-09-30

### Added — export schema 12.1 (additive)

The export moves to schema `12.1`, which adds one optional block; every 12.0
export is still valid input for the 12.x reader, `bibr.validation`'s
`payload_validation()` and the evaluator.

- `extraction.fields` gives the state of each tracked field, so a consumer can
  tell "the paper has no DOI" from "DOI extraction failed" or "the extractor
  declined to choose". For `title`, `author`, `abstract`, `keywords`, `doi`,
  `published`, `journal`, `funding_statement`, `funding`, `paper_type` and
  `bib` it records `{state, source, issues, rule}`. `state` is `extracted` (a value
  was exported), `absent` (the extractor ran and found none), `abstained`
  (for example a blocking `VAL_METADATA_MULTI_ITEM`, or an unresolved
  `VAL_DOI_AMBIGUOUS`), `failed` (the step that produces it failed) or
  `not_attempted` (no LLM, references off). `source` names the step that
  produced the value (`llm`, `title_grounding`, `front_matter_candidate`,
  `layout_title`, `section_header`, `byline_adjacent`, `doc_info`,
  `abstract_section`, `keywords_section`, `llm_recovery`, `credit_statement`,
  `classifier`, `llm_label`, `correction_notice`, `identity`,
  `integrity_statement`, `lexical_anchor`, `native`, or the reference parser),
  `issues` the codes of the warnings and validation issues that explain the
  state, and `rule` the rule of the field's decision that chose the value or
  its absence (`extracted`, `selected_record_title`, `layout_title_fallback`,
  `abstract_section_fallback`, `correction_notice`, `abstained`, ...; null for
  `doi` and `bib`). The block is built from facts the pipeline already records
  and is omitted for a Paper exported outside the pipeline. The conformance
  fixtures gain a 12.0 reader example and an invalid field record.

### Changed — one decision point per metadata field

- The title, authors, abstract, keywords, publication date, journal,
  publisher, paper type (with the OECD fields), the four research-integrity
  statements, structured funding and parsed affiliations are each decided
  once, by one rule in `bibr.extract.field_decisions`, from the candidates their
  producers propose: the model's answer and its grounding repairs, the
  selected-record and layout title fallbacks, the unclassified-heading scan,
  the Abstract and Keywords sections, the PDF doc-info, the empty-author
  recovery and the CRediT statement, the paper classifier and its LLM relabel,
  the correction-notice guard, and the integrity-statement resolution. Once the
  record exists that module is their only writer, and a test fails when
  another module assigns them. Not covered: the DOI, which the identity stage
  decides; the fields a record is built with (volume, issue, pages, ISSN,
  licence, language and the identifiers), which have one producer each; the
  JATS and HTML readers, which build the record they hand over; structured
  funding and affiliations in a run without an LLM, where nothing parses them;
  and the contribution roles the structured-integrity call adds to the decided
  authors in place, which the author receipt records as a `contribution_roles`
  transform.
  The rules keep the precedence of the write sites they replace, so exported
  values are unchanged except one provenance case: when the author call fails
  and the empty-author recovery returns only a translator credit,
  `extraction.fields.author.source` now names the step that failed (`llm`)
  instead of `llm_recovery`. Each field's receipt (the candidates considered,
  the one used, the repairs applied to it and the rule) is kept on
  `Paper.field_decisions`, and `extraction.fields` takes its `source` and
  `rule` from it.

### Changed — export schema 12.0 (breaking)

The JSON export moves to schema `12.0`. It separates what the paper says from
how bibr produced it, and the generated JSON Schema is now a documented
contract. bibr writes and reads only 12.x; a v11 export or core checkpoint is
rejected, as v10 was by 11.0. The drafted 11.1 is retired and was never
released.

- `extraction` now holds everything about how the output was produced, and
  is always present; everything else is the paper. Root keys are emitted in the
  order `paper_id`, `schema_version`, `source`; `metadata`, `author`,
  `affiliation`, `funding`, `text`, `section`, `url`, `bib`, `xref`, `figure`,
  `table`, `footnote`, `eq`; `metadata_match`, `affiliation_match`,
  `funding_match`, `bib_match`; `extraction`. A Paper exported
  outside the pipeline gets a minimal `extraction` block (package version,
  export time, diagnostics, validation) with `settings` omitted.
- The root `validation` block moved to `extraction.validation`. Readers of
  saved files can use `bibr.validation.payload_validation(payload)`, which
  finds it in both 12.x and older exports.
- Figure and table `parts` left the content rows. The whole-object fields are
  now truly whole: a figure detected as several panel crops gets an `image`
  composited from them (it used to be the first panel), and a table continued
  across pages keeps each printed piece's HTML in `html` instead of a lossy
  re-render of the merged cells. Each piece's page and bounding box moved to
  `extraction.float_parts`. Merged figures and continued tables no longer lose
  pieces when a later merge step combines them. With images requested, each
  figure image is now serialized once, not twice.
- Processing fields left the content rows and now live under `extraction`,
  keyed by the rows' IDs: `section[].classification_score` and
  `classification_source` → `extraction.diagnostics.section_classification`
  (an unscored section's score is `null`, not `0.0`); `xref[].tier` →
  `extraction.diagnostics.xref_tier`; `metadata.paper_type_confidence` and
  `oecd_confidence` → `extraction.diagnostics.paper_classification`;
  `bib[].consolidated_fields` (a comma-joined string) →
  `extraction.diagnostics.consolidation` (a list of field names per `bib_id`);
  the opt-in per-sentence `text[]._bbox_2d`, `_font_size`, `_font_bold`,
  `_is_italic`, `_region_type`, `_page_w` and `_page_h` →
  `extraction.text_regions` (same `--region-meta` opt-in); and the root
  `qualification_provenance` → `extraction.qualification`, omitted rather than
  `null` when no LLM task ran.
- Duplicates are gone. `bib[].author` and `editor`, a split derived from the
  printed strings, are removed; `bib[].authors` and `editors` stay exactly as
  printed. `author[].affiliation` is removed; the `affiliation[]` table,
  linked by `author_ids`, is the one source and is now built on every run from
  the byline, with the parsed components `null` when no LLM ran (it used to be
  empty then).
- `xref[].xref_id` and `url[].url_id` are new 1-based primary keys, so every
  record table has one. The xref's target stays in `target_id`; up to v10,
  `xref_id` meant the target.
- Absent values are `null`, never `""`: `author[].given` and `family`,
  `section[].header` and `eq[].df`.
- Closed vocabularies are enums in the schema: `section[].section_type`,
  `bib_type` in `bib` and both match tables, `metadata.paper_type`,
  `metadata.oecd_l1` and `oecd_l2`, the match tables' `service`,
  `source.input_format`, `eq[].comp` and `validation.issues[].severity`. Export
  maps a foreign reference type (`journal-article`, `article`) into the enum and
  drops an off-vocabulary classifier label with a logged warning instead of
  failing the paper. Every token is snake_case: `paper_type` `meta_analysis` and
  `case_study`, `section_type` `data_availability` (was `open_data`), and
  `xref_tier` `paren_numeric`, `flattened_superscript`, `author_year`.
  `input_format` names the format rather than the file extension: `jats` for
  bibr's XML input (was `xml`), `html` for `.htm` too, and `tei` for GROBID
  TEI, which converters into this format write.
- `section[]` holds only the paper's sections. Captions and footnotes are no
  longer sections of their own (`section_type` `figure`, `table` or `footnote`,
  with a made-up header such as "Figure 2" or "Footnote 3"). Their text
  stays in `text[]`, after the body, one row per whole caption or note (not
  per sentence), with a `null` `section_id`, so text search
  still finds them and "the text of Results" is the running text of Results.
  `figure[]` and `table[]` gain `text_id`, the caption's row, and their
  `section_id` is now the section they are printed in (it was the caption's
  section). The new `footnote[]` table has one row per footnote or endnote:
  `footnote_id`, the printed marker as `label` ("1", "*", "†") and `text_id`.
  The `figure`, `table` and `footnote` section types remain for printed
  headings such as "Figures" or "Notes".
- Every id is a 1-based position in document order. Section ids have no gaps
  (a section added late, such as an unheaded abstract, is numbered where its
  text is), and figure and table ids count the paper's figures and tables in
  document order on every input; PDF used the printed number, which left gaps
  where a figure was missed. Ids stay stable for the same input and bibr
  version, not across versions: to match rows across versions, use a figure's
  or table's printed label, a reference's DOI, or the text.
- `xref[].target_id` names a real row or is `null`. A `foot` reference points
  at `footnote[].footnote_id` (it held the footnote's ordinal); `equation`,
  `section` and `supplementary` references are `null` (they held the number
  they print, or `0`, which named no row).
- A `foot` reference no longer claims more than bibr knows. A PDF note printed
  without a mark (an author note, or text taken for a note) gets no reference;
  it used to get one with its ordinal as `contents`, which is printed nowhere.
  A footnote reference has no `start`/`end`: its mark is not in the sentence
  text, and the search for the digit landed on any number there. Its
  `text_id` is approximate: the last sentence of the paragraph holding the
  mark (DOCX), or the sentence before the note (PDF).
- One scale and one spelling per concept. Every score and confidence is 0–1:
  `bib_match[]` and `metadata_match[]` `score` was 0–100. The match tables'
  ISO 8601 `date` is `published_date`, like `metadata.published_date`; `bib[]`
  gains `published_date` (the printed date or year in ISO form), and
  consolidation fills it from the match instead of overwriting the printed
  `bib[].date`. Every DOI is bare and lowercase.
- A group author (a consortium, a JATS `<collab>`) is `author[].literal`, with
  `given` and `family` null; it was in `family`.
- `figure[].image` is a `data:` URI that names its media type
  (`data:image/jpeg;base64,…`); the format used to vary unannounced (JPEG
  crops, PNG composites, whatever a DOCX embedded).
- `extraction.warnings` holds `{code, message}` objects instead of prose
  strings. `code` is a stable UPPER_SNAKE code like the validation issue codes
  (`OCR_PAGE_FAILED`, `REF_SEG_CRF_FALLBACK`, `CROSSREF_ENRICHMENT_TIMEOUT`, …)
  and `message` carries the details (page, counts, exception type). The schema
  pins the code's form, not a list, so another producer can add codes of its
  own; bibr's are listed in the JSON schema reference. An OCR page failure now
  numbers its page from 1, like the region warnings. `bibr batch` ledgers count
  warnings by code, `bibr tables` writes them to `extraction_warnings`, and the
  `*_WARNING_PREFIX` constants in `bibr.extract` are replaced by
  `bibr.processing_warnings.WarningCode`. The OCR disk cache (format 10) and the
  enrichment sidecar (schema 4) store the new shape, so entries written by an
  earlier build are not reused.
- Every field and model in `docs/schema/bibr-export-v12.schema.json` has a
  description, and a test keeps it that way; the documentation site's JSON
  schema page shows them. Both schema documents carry a stable `$id` under
  `https://bibr.org/schema/`. The v11 and v10 schema files stay published,
  frozen. In the strict document `required` means *present*: every key bibr
  always writes is required, nullable or not, so a producer that drops a column
  fails validation. Nullable fields are spelled `"type": [T, "null"]`, the form
  R and code generators read, and identifiers (DOI, ORCID, ROR, SHA-256, ISO
  dates, country codes, CRediT URIs), ids (1-based), offsets and scores carry
  patterns and bounds.
- `xref[]`, `url[]` and `eq[]` carry `start`/`end`: the span of the item
  within its sentence's `text` in Unicode code points (0-based, end exclusive),
  or `null` when it cannot be located unambiguously. `eq[].verbatim` is now
  filled from it.
- Normalized fields sit next to the printed ones: `metadata.published_date`
  (ISO 8601, as precise as printed), `license_url` and `license_spdx`
  (Creative Commons with a known version, CC0), `language`, `pmid`, `pmcid` and
  `arxiv` (declared by JATS/HTML inputs; arXiv also from an arXiv DOI or the
  page-1 arXiv stamp), and `author[].credit_roles` (CRediT term URIs matched
  from the printed roles).
- `source.file_hash` (the first 16 hex characters of the input's SHA-256) is
  replaced by `source.sha256`, the whole digest. `extraction.bibr_version` and
  `build_sha` are replaced by `extraction.producer` {`name`, `version`,
  `build_sha`}, so another tool writing this format can say so. `producer` is
  the software that extracted the content; the new `extraction.converter`, of
  the same shape, names a tool that wrote another extractor's output into this
  format, and is `null` in bibr's own exports. A file converted from GROBID TEI
  has producer `grobid` and the converter, and its `source` is the PDF GROBID
  read when the converter has it, else the TEI (`input_format` `tei`), so
  `source.sha256` joins it to a bibr export of the same PDF. A converter
  keeps the producer's `completed_at` (now the time the content was
  extracted) when it has it, takes `paper_id` from `source.file_name`, and
  starts its own warning codes with its name (`METACHECK_…`); a tool that
  rewrites an export keeps its `schema_version` and every key, including
  those of a later 12.x it does not know.
- `paper_id` is required and never `null`: `--paper-id`, else the input file's
  stem, as `bibr batch` and metacheck already name papers. It used to be the
  DOI, which changed whenever a later bibr read the DOI differently. `bibr
  batch` writes its own corpus-unique id (the name of the JSON file) into each
  export.
- One geometry convention for every bounding box: `[x0, y0, x1, y1]` in PDF
  points on the page as displayed, measured from the top-left corner. The new
  `extraction.pages` gives each page's width and height. `float_parts[].bbox`
  and the caption and region boxes were in the layout model's 0–1000 space;
  `text_regions[].bbox_2d` was in points from the bottom-left and is now `bbox`,
  with the row's `page_number` replacing the per-row `page_w`/`page_h`.
  `extraction.regions` drops `bbox_height`/`bbox_width` (derivable from
  `bbox`), and its `char_density` and `estimated_line_height` are now per point.
- The match tables carry the identifiers Crossref records hold: `author[]`
  entries gain `orcid` and `affiliation` (name and ROR ID), and each record
  gains `funder` (name, Open Funder Registry DOI, ROR ID, award numbers),
  `license_url` (the version-of-record license; text-mining licenses are
  skipped) and `license_spdx`.
- New `affiliation_match` and `funding_match` tables hold the ROR organization
  matched to each affiliation string and printed funder name (ROR ID, name,
  country code, and for funders the Open Funder Registry DOI). They are filled
  when enrichment runs (`--crossref`), with `ROR_ENRICH=false` to skip ROR. Only
  ROR's own recommended (`chosen`) match is kept; strings without one stay
  unmatched. `ROR_CLIENT_ID` raises ROR's rate limit from 50 to 2000 requests
  per 5 minutes; matching is capped per paper by `ROR_ENRICH_TIMEOUT` and never
  holds an export back.
- The schema documents in `docs/schema/` are dedicated to the public domain
  under CC0 1.0; the software stays AGPL. Example valid, invalid and
  newer-minor exports live in `tests/fixtures/schema_conformance/`, checked
  against both schema documents.
- `Result` exposes every root table as `Records`, now including
  `affiliation`, `funding`, `footnote` and the `metadata_match`,
  `affiliation_match` and `funding_match` tables.
- `figure[]` and `table[]` gain `label`: what the caption prints after the
  word, as printed without whitespace (`3`, `3.1`, `S2`, `A1`, `IV`, `C`); a
  "Supplementary Table 4" caption is labelled `S4`. It is read from PDF, DOCX
  and HTML captions and from the JATS `<label>`, and is `null` when none was
  printed or detected. Figure and table references now resolve by it, compared
  case-insensitively without whitespace, instead of taking the printed number
  as the id: "Table 3.1", "Table S2", "Figure A1" and "Table IV" link, and a
  float bibr missed no longer shifts every later link. When no float of a kind
  has a label, "Figure N" links the N-th figure by page and reading order. A
  reference whose label names no float, or two, is still exported with a
  `null` `target_id`; it used to be dropped. A piece captioned as a
  continuation ("Table 3 (continued)", "Figure 3. Cont.") that was not merged
  into its float does not count as a second float with that label. "Table S2" and "Supplementary
  Table 2" are `table` references when an extracted table carries that label
  and `supplementary` ones otherwise. `extraction.diagnostics.xref_tier`
  records `label` or `position` for every figure and table reference.
- 12.x is additive-only: new optional fields and new enum values may appear in
  any 12.x release, and the reader model and reader schema accept both. Any
  rename, move, removal, type change, new required key or dropped enum value
  needs 13.0.

### Fixed

- A court decision cited in a note is now a reference when the notes stand in
  for the reference list. The reference parser read "Civ. 1re, 16 juill. 1998,
  D. 1999. 306" as no work at all, kept the commentary before a decision ("…
  en chocolat : TGI Laval, 16 févr. 2009, …") as its title, and exported each
  second reporter after a semicolon ("; RLDI 2009, n° 50, p. 8") as a work of
  its own. A decision (a court, chamber or parties, then a day-month-year
  date) is now cut out of the note as one citation, titled by its court, date,
  case number and parties ("Cass. 1re civ., 16 mai 2018, n° 15-14.023") and
  dated by the year of its date, with the `ner` parse; its second reporters
  are dropped. A dated newspaper ("Le Figaro, 18 déc. 2014") is no decision.
  A decision cited by long party names keeps all of them ("CJEU, Bashar
  Ibrahim and Others v. Bundesrepublik Deutschland and Bundesrepublik
  Deutschland v. Taus Magamadov, …"), and a lead-in before the court ("See
  CJEU, …") is dropped.
- A surname the PDF text layer spaces out, as it does small capitals
  ("Christine Ze l le r , Des enfants maltraités au Québec ?", "J.F. Bo u l a
  is"), is joined again in a note citation when the notes stand in for the
  reference list. Left spaced out it read as no name: the commentary before
  it stayed in the citation, and the parser took byline and title for one
  title. The repair needs a first name or initials before the surname and at
  least two single-letter pieces in it, so "Y. Wu et al." stays as it is.
- An undated note citation of a classical work by book and chapter ("Plinio,
  Historia Natural, V, 45", "Diodoro de Sicilia, Biblioteca histórica, III,
  32, 4.") keeps its author and work when the notes stand in for the
  reference list. With the `ner` parse the tagger read the author, or
  nothing, and no title, so the reference matched no work; a citation the
  tagger gives no title now takes the work as its title.
- A note citation whose title opens on a year ("Thomas A. Durkin and Gregory
  E. Elliehausen, 1977 Consumer Credit Survey (Board of Governors of the
  Federal Reserve System, 1978), p. 72") keeps its title when the notes stand
  in for the reference list. With the `ner` parse the tagger read the title's
  year as the work's year and the rest of the title as the container, so the
  reference had no title and the wrong year. When the tagger gives no title
  and its year is the one the title opens on, the title is kept whole and the
  year comes from the bracketed imprint.
- Initials joined by a hyphen after a period ("J.-M. Bruguière", "P.-B.
  Hugenholtz") now read as a name in note citations, as "J-M." already did.
  A citation opening on such a name after commentary ("… cité par P.-B.
  Hugenholtz, « Chronique des Pays-Bas », …", "… (J.-M. Bruguière, Droit des
  propriétés intellectuelles, Ellipses, 2018, p. 17)") was not found: the
  commentary stayed its title, or the work was lost.
- A note citation led in by "lire" ("À ce sujet, lire Jean Pineau, La
  famille, …") or by an author's title after "par" ("… notamment par le
  professeur Hélène Dumont, Le contrôle judiciaire …") now starts at the
  author's name. The commentary before it had stayed in the citation, so the
  parser took it for the title.
- Native PDF text keeps the spaces between words at the edge of a layout
  region, and a ligature no longer splits a word. pdfium gives a space a flat
  box on the baseline, below the centre of the letters around it, so a region
  whose bottom edge crossed a line between its baseline and the letters'
  centres kept the words but dropped the spaces ("MODELANALYSIS"). A flat
  space box now takes the vertical centre of the glyph before it when that
  glyph stands on the same baseline. It is never lowered to a comma below the
  baseline, and never raised to a closing quote. After a superscript
  citation it usually stays at the height of the glyph that follows. A space
  some fonts draw inside a ligature's box ("Traffi cking") is dropped when
  the next glyph starts where the ligature ends; after a word-final ligature
  it stays a word space. Only the spaces a region reads change.
- Native PDF text is read through the page box pdfium renders. Layout regions
  are found on the rendered page, the CropBox clipped to the MediaBox, either
  of them inherited from the page tree, but native text mapped them back
  through the page's own CropBox entry, which falls back to a US Letter
  MediaBox when the page inherits its box. On such an A4 page every region
  read the text some 45 pt lower and could lose the first letter of its
  lines: the title region read the byline, and the paper exported an author's
  name as its title.
- A title the metadata LLM returns joined with its translation keeps only the
  version printed first. The prompts ask for that version, but the model
  still returns both at times: joined with " / " when each is printed on rows
  of its own, or with the translation the title row prints in brackets after
  it. Grounding accepted the join because each half is printed. When the two
  halves read as one title in two languages or scripts (each at least three
  words and, when function words tell the language, two of them on each
  side), the version printed first in the selected record is kept and a
  `VAL_TITLE_REGROUNDED` warning is added with evidence
  `reason:title_parallel_versions_joined`. Both joined versions must be
  printed as such. The title before the brackets must be printed, and not
  only after its bracketed translation, which may be the model's own. Any
  other title, including one with three or more versions, is left alone.
- The reference locator keeps the paper's own list when the page layout hides
  or doubles it. Rows printed above the paper's title on its first page (the
  end of the previous article on a scanned journal page, under the same
  "References" heading) are no longer taken as its references; when nothing
  else is left the next candidate is tried. When no section holds the list,
  a references heading printed run-in at the start of a body row
  ("Bibliography.—1. Dreyer, …") opens it, up to the first row that reads as
  neither a list number, an entry onset nor a dated row, and a references
  heading that heads no rows takes the tables declared under it when the
  layout model read the list as tables (one row per table row, at least half
  of them dated), instead of `REF_SECTION_NOT_FOUND`.
  `reference_boundary_reason_flags` records each case
  (`preceding_article_rows_dropped`, `run_in_reference_heading`,
  `reference_table_rows`).
- The row printed just above a reference list (the acknowledgements, a data
  availability statement, a closing sentence) is no longer taken into the
  list, and exported as a reference of its own, when the list's first row
  has no year but opens entry 1 of a numbered list ("1. Schyver Grace. A
  History of Illinois.", its year on a later line) or is a bare "Family,
  Given" name whose year opens the next row ("Rischel, Jørgen" / "1974:").
  The row above is still taken as the head of the first entry when the
  list's first row reads as the middle of an entry, or when the list opens
  on a bare name and the row above itself opens on a "Family, Given" name
  ("Fortescue, Michael, and" above "Rischel, Jørgen" / "1974:").
- A references heading that the OCR misread ("BIBLIOGRfU'HIE." or
  "BIBLIOGRAPHI€." for "BIBLIOGRAPHIE.", printed on a line of its own inside
  the closing section) now opens the reference list instead of
  `REF_SECTION_NOT_FOUND`, when no other heading was found. The row must be
  one word in capitals within two letter edits of a references heading
  ("bibliography", "bibliographie", "bibliografia", "references",
  "referencias", "referenzen", "literaturverzeichnis") with the same first
  letter and a length at most one letter apart, and the list is the rows
  after it that read as list rows, as for a run-in heading, with at least
  three dated rows.
  `reference_boundary_reason_flags` records `misread_reference_heading`.
- A reference list no longer runs on into what is printed below it (the next
  item on a newsletter page, author biographies and addresses, a licence or
  a publisher's note), which could come out as extra references. The rows
  after the last entry of a numbered list are cut when the printed numbers
  are exactly 1 to n, the layout model read the last entry as a reference
  region, the last entry ends on a full stop, a digit or a closing bracket,
  and at least two unnumbered rows follow, all from other regions it did not
  read as references, the first opening in a capital on the last entry's
  page. An entry that breaks off mid-title, or goes on over the page, keeps
  its tail even when the tail opens in a capital.
  `reference_boundary_reason_flags` records `numbered_list_end_trimmed`.
- Old-style author-year bibliographies are parsed one work per reference.
  An entry that prints several works under one byline ("Ehrke, G., 1931,
  Arch. wissensch. Bot., 13, 221; 1932, 17, 650.") gives the NER parser each
  later work with the byline in front, in a list written in that style and
  only when the years do not decrease and the entry has no DOI or link; the
  receipt records `same_byline_works_split`. In a list that marks a repeated
  byline with a dash, an entry run on after the previous one's pages or into
  the same segment on a new line ("… 24: 65-96. -1931b. The cytological
  theory …", "- and Dark, S. O. S. 1932. …") reaches the parser as an entry
  of its own (`inline_dash_entries_split`); a dash and year followed by a
  volume, issue, part, book or pages area ("– 1973. V. 39", "– 2001. N 5",
  "– 2001. Vyp. 5", the year area of a transliterated GOST list) opens no
  entry.
- A numbered reference list that prints several works under one number
  ("[18] J.D. Bekenstein, …, 2333-2346. J.D. Bekenstein, …", "[30] J.F.
  Plebanski, …, 2511; J. Samuel, …") gives the NER parser one entry per
  work. Unnumbered fragments of an entry ("Phys. Rev., D9 (1974),
  3292-3300.", which parsed as no reference) first rejoin the numbered entry
  above them when the next entry carries the following number and the entry
  above does not already close on a number and a period; a later work
  splits out only where an initials-first byline follows a page, year or
  preprint number, and entries with a DOI or link stay whole; nothing splits
  where the later works would match or outnumber the numbered entries, which
  would keep the list numbers in the parser's input. Each entry keeps its
  place with its first work and the later works follow the list, without
  a row of their own, so an in-text "[n]" still links to entry n. The receipt
  records `numbered_fragments_joined` and `numbered_works_split`.
- Chinese, Japanese and Korean author names now ground against the byline
  however it is spaced. A byline printed one character per token
  (奥　山　正　司) or with the family and given names run together no longer
  makes the extracted author (奥山 正司) read as fabricated
  (`VAL_AUTHOR_FABRICATED`), which left the paper without authors.
- Byline rows printed between the first-page title and the abstract reach
  the author call even when the section classifier types them as endnotes
  or acknowledgments. When the parser promotes the cells of a grid or
  column byline to headings, the mistyped cells dropped out, and their
  authors with them, because the page-1 byline rescue runs only for a paper
  with no byline at all. Rows in that gap (it opens at the parser's detected
  title and needs a closing abstract, keywords or body section) are now
  admitted on name evidence: a byline-shaped heading that is no field label
  ("Author Note", "Corresponding Author:") and has no colon, a name over an
  e-mail address, or a paragraph spanning several layout regions whose
  first region reads as a byline (a byline row merged into a correspondence
  block). An editorial or metadata line there ("Edited by Jane Smith",
  "Handling Editor: Jane Smith" over her e-mail address, "Received 12 March
  2020", "Data Availability") is admitted on none of these grounds. Only
  the words outside an e-mail address make a line editorial, so an author
  whose address names a history department or an ethics centre
  (jane.smith@history.example.edu) still counts as a name over her address.
- On a first page that prints no byline ahead of its abstract, an author's
  name set above the title that layout labels a page header ("Hubert
  Heinen" over "German-Texan Attitudes toward the Civil War") now reaches
  the author call; the parser filed it with the running heads, and the
  front matter had no author text at all. The row joins the front matter as
  plain text, as the first page prints it (a later page may repeat the head
  in other casing), only when it is a bare person's name ending just above
  the title: no word in capitals, no "&", no journal, article-type, section
  or editor word in English or a Romance language ("Educational Review",
  "Case Report", "Scientific Reports", "Revista de Psicología", "Special
  Issue", "John Smith, Editor"), and not the title's own words set as a
  short running head. Its shape alone never makes it the title or a record
  root. Byline-shaped rows after the abstract (a German keyword line, a
  body heading that names a theorist) no longer keep it out.
- A paper with a repository cover page that reprints its title block (the
  title, the translated titles and the byline, printed again on the
  article's first page) was exported with only its first author. The rows
  under the title repeat on both pages as a block, the parser filed every
  copy with the running heads, and the author call read only the closing
  author biographies. On a first page that prints no byline ahead of its
  abstract, a row of that block now reaches the author call, on the same
  terms as a name set above the title: layout labelled it body text, it sits
  under the title, the text of every row between the title and it is a
  running head too, and it is nothing but two or more people's names,
  separated by commas, semicolons, "&" or the word joining the last two
  ("and", "et", "en", "und", "og", "och"). A row that names an institution,
  repeats the title's own words, or has a name made only of words the paper
  prints in lower case elsewhere (a translated title set in title case) is
  not taken for names. The byline is read right after the title, and the
  title no longer takes the cover's next heading ("Édition électronique") as
  its subtitle.
- A scanned page that carries the invisible text layer an OCR engine adds to a
  scan (a page-sized image under text in an invisible render mode, as Acrobat
  Paper Capture, ABBYY and Tesseract write it) is now read with OCR instead of
  that legacy layer, which misread titles and garbled reference lists. No text
  lines or font sizes are taken from such a page. If OCR returns no text for
  the page, as in an OCR outage, its regions fall back to the layer text, and
  so does any region of the page whose OCR request failed. The page then
  carries an `OCR_TEXT_LAYER_FALLBACK` warning in place of `OCR_REGION_FAILED`
  for those regions; serve does not cache such a result and the OCR cache does
  not store it, so the next run reads the page with OCR again.
  Pages whose text is mostly visible, including pages on a background image,
  keep their text layer. Set `OCR_NATIVE_TEXT_REJECT_INVISIBLE_LAYER=false` to
  trust these layers as before.
- The local paper and section classifiers no longer take the GPU memory a
  managed vLLM server needs. Free VRAM was measured once and each model was
  checked against it alone, so both could land on CUDA when only one fit; the
  second model's check now subtracts what the first one took. The check also
  left nothing for the managed PaddleOCR-VL vLLM server, which claims 92% of
  the GPU and, with a cloud LLM, starts after the classifiers have loaded, so
  on a 24 GB card the classifiers took its room and OCR could fail to start.
  The picker now keeps free what the managed vLLM servers the run may start
  claim (that OCR server and the local vLLM LLM at `LLM_LOCAL_MEM_FRACTION`:
  both when they fit on the GPU together, else the larger), and a classifier
  that does not fit beside that and the safety reserve runs on CPU, with the
  same results, only slower. With automatic OCR on x86 Linux, a 24 GB card now
  runs both classifiers on CPU. `ML_PAPER_CLASSIFIER_DEVICE` and
  `ML_SECTION_CLASSIFIER_DEVICE` still win, and a model pinned to `cuda` that
  way comes off the other model's budget.
- JATS input keeps the paper's structure instead of flattening it. References
  accumulate across every `<ref-list>` with one continuous counter: a later
  'Methods references' list extends the main bibliography instead of replacing
  it, nested Springer-style wrappers contribute their refs and rows, and a
  `<ref-list>` that is a back `<sec>`'s substance reuses that section while
  one nested in other prose opens its own references section. An
  `<alternatives>` emits one representation — MathML when present, else the
  TeX body without its document preamble — and the same trim applies to a bare
  `<tex-math>`, so LaTeX preambles no longer pollute sentences. Figures,
  tables and display formulas nested inside `<p>` are registered as figures,
  tables and formulas instead of being merged into the paragraph text, with
  captions, table footnotes and every grid of a multi-table wrap kept, and an
  article- or back-level `<floats-group>` is walked the same way. Body
  `<boxed-text>`, `<fig-group>` (including grouped eLife figures),
  `<supplementary-material>` and `<list>` wrappers beside `<p>` are kept too,
  with each wrapper heading and caption title emitted once and list and
  footnote markers left out of the sentences. Back-matter `<notes>`,
  appendices, glossaries and biographies become sections built from their
  titles (data-availability notes typed as open-data, COI statements as
  conflicts, financial disclosures as funding). Author affiliations resolve
  multi-id `rid` references and shared group-level `<aff>` elements, never
  inheriting an affiliation another group claims, and a consortium byline
  appears once as an organization followed by its credited members. Body
  `<ext-link>`/`<uri>` targets are recorded as links with their display text
  (bare-DOI hrefs as `https://doi.org/` URLs; scheme-less accessions skipped),
  each attributed by anchor offset to the sentence holding it, so a short
  display text no longer lands on an earlier sentence that happens to contain
  it. HTML and ePub `<a href>` anchors are attributed the same way, to the
  sentence holding them rather than the paragraph's last sentence. Reference
  rows prefer the printed `<mixed-citation>` text — every citation in the
  `<ref>` — else the separated fields of an `<element-citation>`,
  `<nlm-citation>` or `<citation>`, with the label kept apart and sibling
  notes in document order; a note never replaces the citation.
- Settings, presets and `config set` now go through one parser, so a preset
  or written value behaves exactly like the same line in `.env`: comma and
  JSON-array lists arrive parsed, `Literal`/case validators run, and the
  Ollama RPM, OCR region and resolver-enrichment auto-tunes apply
  (`BIBR_RESOLVER_URL` in a preset raises `enrich_concurrency` to 16, as in
  `.env`). `bibr preset use` validates through the real settings model
  before writing, and `chew --preset` / `batch --preset` and the demo
  validate on apply; a preset that adds any failure beyond what the current
  environment already reports — including model-level errors, alias
  spellings and lowercase keys that never mention the preset's own key —
  raises a `ConfigurationError` naming the preset file and the setting
  instead of corrupting `.env` or crashing with a traceback (the error says
  `Fix the preset file`), while a preset that is valid on its own still
  applies when an unrelated setting is broken, and unknown preset keys
  are still reported. `bibr preset show`/`diff`/`save`/`use`/`rm` with a bad
  preset name (for example a name with a space or `..`) and `chew --preset`
  with such a name now exit 1 with a message naming the preset instead of
  printing a traceback.
- `parse_env` (used by `preset save`/`diff`/`show`) now reads `.env` files
  with the same dotenv parser the runtime uses, so inline comments, `export`
  prefixes and quoted escapes no longer bake comment text or quote
  characters into snapshot values. `merge_env` rewrites every duplicate
  definition of a key (including `export KEY=` lines), so the runtime can no
  longer read back an older duplicate. The `*_MAX_TOKENS` tuning knobs and
  `JOBS_KEY_PREFIX` are no longer mistaken for secrets and excluded from
  snapshots, while third-party secrets
  (`AWS_SECRET_ACCESS_KEY`, `*_PASSWD`, `*_CREDENTIALS`, `*_KEY` and
  friends) are still excluded and redacted.
- `bibr config example --full` renders lists as comma values, `None`
  defaults as `null`, and factory list defaults as their value, so every one
  of its lines loads unchanged when uncommented. `BIBR_RESOLVER_SOURCES`
  also accepts the JSON-array form the resolver itself parses. `bibr config
  set` validates through the real settings model and attributes failures to
  the key being set, so an unrelated invalid value no longer blocks the
  write — including a value that is only valid together with `.env` context
  (a private `OCR_BACKEND` with its `OCR_PROFILE` in `.env`); error messages
  name the env var (alias spellings verbatim, so no more `OCR_OCR_LOCAL_GPUS`)
  and malformed mappings name the setting instead of printing a
  `SettingsError` traceback.
- CLI status lines and hints no longer drop bracketed text. `bibr doctor`
  printed `Install with: pip install 'rapid-mlx'` for the Rapid-MLX backends,
  because Rich read `[guided]` as a style tag and removed it; any error that
  names a package extra, such as `bibr chew --ocr glm-rapid-mlx` without the
  launcher, lost it the same way. Brackets that name no style are now printed
  as written, and so is a closing tag with nothing left to close, such as
  `[/tmp/x]` in an error message, which used to crash the command with a
  `MarkupError`. Deliberate markup such as `[cyan]bibr setup[/cyan]` still
  renders, and text a caller has already escaped shows no backslashes.
- `bibr demo` kept every uploaded paper and every JSON download in the temp
  folder until something else cleaned it: Gradio's cache was never cleared,
  and each download was written twice, once outside that cache. It also
  turned the OCR disk cache on, which keeps each paper's OCR text with no
  expiry. Uploads and downloads are now deleted at most five minutes after
  they turn an hour old (`DEMO_CACHE_TTL_SECONDS`; `0` keeps them, and a
  value that is not a whole number of seconds stops the demo at start), and
  all of them when the demo stops. The demo now turns the OCR disk cache on
  only when it keeps its files (`DEMO_CACHE_TTL_SECONDS=0`) and `CACHE_OCR`
  is not set. An upload over `DEMO_MAX_FILE_SIZE_MB` is now refused while it
  arrives (HTTP 413) instead of after it has been stored.
- The `bibr demo` summary card showed an extracted title, DOI, paper type,
  domain and keywords as Markdown, so a crafted PDF could make the viewer's
  browser load an outside image or show a link. They are now shown literally.
- `table[].contents` keeps the cell text the paper printed. The OCR engines
  return a PDF's tables as HTML, and HTML and ePub input carries them as HTML
  too. That HTML was read with pandas type inference, so every column that
  looked numeric was rewritten: "2.50" became "2.5", "007" became "7",
  "1,234" became "1234", a decimal comma was read as a thousands separator
  ("1,5" became "15", "0,25" became "25"), an integer column with one empty
  cell came out as "12.0", and "TRUE" became "True". A cell printing "NA",
  "n/a" or "None" came out empty from a PDF and as "nan" from HTML or ePub,
  where every empty cell was "nan" too. A PDF table without a header row,
  whose first row becomes the header, could get headers such as "2019.0".
  Cells now keep their printed text and an empty cell is "", and tables keep
  the shape they had before. A table printed as an image is now kept
  with its caption and empty `contents`, so a mention of it resolves: in HTML
  and ePub input a `<table>` with no cell text whose caption prints a table
  label ("Table 3. ..."), in JATS a `<table-wrap>` with a label or caption but
  no `<table>` with rows. An HTML table with a span such as `colspan="2px"` is no longer
  dropped.
- A table continued across pages no longer gets its repeated header as a data
  row in the middle of `contents` when the later page prints the header with
  different spacing, case, dashes or punctuation ("Mean(SD)" under
  "Mean (SD)", "p value" under "p-value"), as per-page OCR often reads it.
- Text from DOCX, JATS, HTML, ePub and the PDF text layer no longer goes
  through the late clean-up meant for OCR output. That clean-up ran on every
  sentence of every input. It fused "a 2 x 2 x 3 design" into "a2x2x3" and
  "Items 1 2 3" into "Items 123". It deleted the underscore from identifiers,
  file names and email addresses (`age_group`, `NM_022770`, `RRID:SCR_003070`,
  `john_smith@uni.edu`), and it turned `10^6` into `106`. It also read two
  literal dollar signs as a math span and deleted them along with the
  underscores between (`df$age_group`, "US$ 60 to US$ 1,419", `$SAMPLE_R1`).
  Each sentence now records whether any of its text came from OCR, and only
  OCR text gets those repairs. DOCX inline equations are still unwrapped and
  flattened, one glued to a word included ("the $n$th" reads "the nth"),
  because each sentence also records the `$…$` spans the parser wrote.
  Elsewhere in document text only a tightly delimited `$…$` counts as math,
  as JATS tex-math writes it; two literal dollars that happen to fit that
  shape are still unwrapped. In OCR text, `_x` and `^x` are now flattened only
  inside `$…$` and `\(…\)` math, email addresses are protected like URLs, and
  "2 x 2" and "2 × 2" are no longer fused. OCR text keeps the spaced-run
  collapse, which repairs OCR's character spacing ("1 7. 9 0 6"), so an OCR'd
  "Items 1 2 3" still reads "Items 123"; narrowing it further waits on data
  from a GLM-OCR run. The PDF text layer sometimes extracts a superscript or
  subscript as a separate token ("R 2 ,", "r 2 ¼"). The old clean-up fused
  those by accident; they are now kept as extracted.
- The per-region OCR clean-up no longer touches the PDF text layer, and it no
  longer damages formulas and numbers. On text-layer regions it split "U.S."
  into "U. S." and "e.g." into "e. g.", and it broke a DOI that opens a line
  into "10. 1038/…". It cut a table of contents longer than 2,048 characters
  with spaced dot leaders to its first entry. It also turned a printed "* p <
  .05" into a bullet. Those regions are now only trimmed. In OCR output, a
  formula that starts with `\theta`, `\tau`, `\text`, `\tilde` or `\times` no
  longer loses its leading `\t`; on the default Paddle profile it exported as
  "heta_{t+1} = …". The list-marker spacing ("1.text" → "1. text") no longer
  applies to decimals, DOIs, abbreviations or formulas. The repeated-content
  trimmer keeps the text after a repeated run instead of dropping the rest of
  the region. A formula region that holds two formulas ("\(a\) + \(b\)") keeps
  its delimiters, and one wrapped in single dollars is no longer nested inside
  `$$`.
- HTML and ePub text keeps inline markup attached to its word. The parser put a
  space around every element, so `H<sub>2</sub>O` read "H 2 O",
  `m<sup>6</sup>A` "m 6 A" and a linked citation "( Figure 1 )". Now only
  block-level elements separate words, as in the JATS parser; like there, an
  exponent joins its number (`10<sup>6</sup>` reads "106"). eLife publishes
  each of its 984 test articles as both HTML and JATS. The share of HTML
  sentences that also appear word for word in the same article's JATS rose
  from about 24% to 41%.
- JATS and HTML text no longer splits inline MathML at the whitespace
  publishers put between its elements. PLOS and eLife pretty-print MathML
  (`<mi>t</mi> <mo>-</mo> <mn>1</mn>`), and the parsers kept that whitespace,
  so a formula read "( 0 , 2 . 5 )" or "y ¯ t - 1". The late clean-up's
  spaced-run collapse fused some of those runs back by accident, but it also
  fused prose, and it no longer touches document text. The parsers now drop
  whitespace between MathML elements as a renderer does, so "(0,2.5)" and
  "y¯t-1" read as they do from a publisher that writes none. They keep a
  space where it separates words: "ln dbh", "0.93 GeV", "direct effect"
  spelled one letter per element, a word after a comma, a function name
  before a bare argument ("sin x"), and the text around the formula. They
  also keep it between two numbers, so the parts of a fraction read "1 2" and
  not "12"; an index pair (x with 1 below and 2 above) reads "x1 2". An
  `<mspace>` (`\quad`, `\,`) and, in JATS as in HTML, a matrix row or cell
  now separate the text around them, whitespace or not: "E_{t-1} \quad
  0<λ≤1" reads "Et-1 0<λ≤1", and a matrix that read "(2112)" reads
  "( 2 1 1 2)". Other letters and digits still close up, across a fraction
  bar, a product or a script too, as they do from a publisher that writes no
  whitespace: a/b reads "ab", and a unit set as an upright `<mi>` after a
  number reads "5m" (in `<mtext>` it keeps its space).
  Measured against the parsers that kept every such space, on the 885 test
  articles that contain a MathML element (PMC_sample_1943, eLife_984 as JATS
  and as HTML, PLOS_1000): 3,329 of their 40,308 formulas read differently.
  Spaced decimals ("2 . 5") in them fell from 121 to none and spaced
  differences ("t - 1") from 346 to none. No space between two digits and
  none at an `<mspace>` is lost. Twenty closed spaces join two tokens of two
  letters or more, between terms of a product ("m3hgNa"), the parts of a
  fraction ("e-diλi") or a sum and its limits. Dropping every such space
  would have joined 187 ("lndbh", "directeffect").
- The Ollama provider sent every request to `/chat/completions` under
  `LLM_OLLAMA_BASE_URL`, and Ollama answers that with 404. With the default URL,
  `http://localhost:11434`, which is also what `bibr setup` writes, every paper
  failed at its first LLM call, and so did the setup wizard's connection test.
  Ollama serves its OpenAI-compatible API under `/v1`. bibr now adds `/v1`
  unless the URL already ends in it, so both forms work. The wizard no longer
  lists models from `/v1/v1/models` when the URL is typed with `/v1`.
- `bibr doctor` and the `bibr setup` connection test now send their test
  request through the provider adapter that extraction uses. Both built their
  own client, with a 64-token cap. For the default `gemini-3.5-flash-lite`
  they left out the thinking budget the Gemini adapter always sends. For
  OpenAI they sent `max_tokens`, which reasoning models such as the wizard's
  `gpt-5-nano` reject, where the adapter sends `max_completion_tokens`. The
  test could therefore fail a setup that `bibr chew` runs. Doctor also skipped
  Ollama; it now tests it like any other provider. When the wizard's test
  fails for Ollama, it offers to change the base URL. It used to ask for an
  API key and write the answer to `.env` as a line with no name, `=<key>`.
  Both tests now give up after twice `LLM_TIMEOUT_SECONDS`, the limit `bibr
  chew` puts on one LLM call. A server that accepted the request and never
  answered kept them waiting on the SDK's own timeout instead, which for the
  OpenAI SDK that Ollama and OpenAI-compatible servers go through is 600 s per
  attempt.
- `bibr setup` could leave an older `LLM_API_KEY`, `LLM_BASE_URL` or
  `LLM_BACKEND` in effect behind the provider just chosen. Merging into an
  existing `.env`, the default, keeps every key the wizard does not write, and
  `~/.bibr/.env` still applies under a new `./.env`. The Google, Anthropic and
  Groq adapters send `LLM_API_KEY` in place of their own key, so switching
  from OpenAI to Google sent the old OpenAI key to Gemini, while the
  connection test, which used the typed key, passed. Choosing a provider now
  also writes `LLM_BACKEND=cloud`, and a blank `LLM_API_KEY` or `LLM_BASE_URL`
  where none was entered, and the connection test uses those same values.
- `bibr doctor` checks the LLM the way `bibr chew` does. `LLM_BACKEND=local` is
  resolved to the backend chew would start on this machine; doctor used to
  check it as a cloud provider and ask for a key. The provider's credentials are
  checked by its adapter. `LLM_API_KEY` now counts for Google, Anthropic and
  Groq, and an OpenAI-compatible server set with `LLM_BASE_URL` needs no key.
  A managed local backend fails when chew's preflight would refuse it, for
  example vLLM on a machine with no NVIDIA GPU, which doctor passed. An unknown
  `LLM_BACKEND` value is reported instead of being checked as cloud.
- `bibr doctor`'s OCR check now fails where `bibr chew` refuses a PDF. With
  the default `OCR_BACKEND=paddle` on Windows, or on Linux without a GPU that
  fits paddle-vllm, the automatic chain is glm-llama alone. Doctor now looks
  for llama.cpp there, where it used to warn that availability was unverified.
  It fails when no runtime of the chain can start, when
  `OCR_BACKEND=paddle-vllm` has no GPU that fits it, and when a cloud vision
  backend (`gemini`, `openai`, `anthropic`) has no API key.
- `bibr doctor` no longer fails when the working directory has no `.env`.
  Settings come from `~/.bibr/.env` and `./.env`, or from `BIBR_ENV_FILE`.
  Doctor now names the files it read, and warns when there are none, because
  configuration from the environment alone is valid. `bibr preset` uses the
  file whose values are in effect, which is the last existing file of that
  chain. `preset save` and `preset use` therefore work when the configuration
  lives in `~/.bibr/.env`, and `save`, `use` and `deactivate` name the file.
  The demo's preset picker reads the active preset from the same file.
- `bibr doctor` reports a missing `uv` as a warning instead of a failure.
  `python -m pip install bibr` is a documented setup, and only the uv-managed
  vLLM and MLX-VLM runners need uv. Their own checks still fail without it.
- Reference enrichment (`--crossref`) rejected the correct Crossref or
  resolver record for references printed in most citation styles. The
  author-initials check took "and", "et" or "und" for a first name
  ("Smith, J. and Weber, E. U." read Weber as "A."), kept only the middle
  initial of "Jeffery M. Sobal", and vetoed a record whenever a reference cut
  short by "et al." printed one of two co-authors who share a surname. It now
  reads a given name on either side of the surname, treats conjunctions as
  separators, skips the second half of a hyphenated surname and pools
  co-authors who share one, and still rejects a different person with the same
  surname. Surnames now also match without their diacritics or with an umlaut
  spelled out ("González" and "Gonzalez", "Müller" and "Mueller"), and an
  organization author no longer counts as a surname that fails to match.
- A title search could accept a different work from the one the reference's
  own DOI names. When the DOI lookup failed with a timeout or server error,
  the Crossref title search took any record with a matching title, a preprint
  of the article for example, and consolidation filled the reference's gaps
  from it. A printed DOI that parses now admits only a record carrying that
  DOI, on the Crossref title and fingerprint searches as on the resolver
  fallback, which already had this rule. The Crossref search, the resolver
  search and the resolver fallback now share one matcher, so their rules
  cannot drift apart again.
- A generic title ("Introduction", "Emotion regulation") matched any record of
  that title by an author of the same surname in about the same year. A title
  of three words or fewer is now rejected when the printed volume disagrees
  with the record's, or when the printed container does, unless the printed
  volume and first page both agree with the record's: those identify the
  article even when the container is an abbreviation the matcher cannot
  expand, such as "PNAS". Any title is rejected when both the printed volume
  and the first page disagree with the record's. A value missing on either
  side counts for nothing.
- Crossref titles and journal names kept their inline markup
  (`CO<sub>2</sub>`, `<i>Drosophila</i>`, `&amp;`). The tags cost enough
  similarity to reject the correct record, and an accepted match carried them
  into `bib_match` and, through consolidation, into `bib`. Titles and
  container names from Crossref and the resolver are now plain text.
- On 2,312 printed references, each paired with the recorded Crossref record
  its printed DOI names, the title matcher with all of the changes above
  rejects 130 of those records, down from 798, mostly where the printed title
  differs from the deposited one.
- With `BIBR_RESOLVER_AUTHORITATIVE=true`, a failed resolver prefetch left
  every reference without a DOI unmatched and never asked Crossref, although
  the log said it was falling back to Crossref. Those references now go to
  Crossref. `BIBR_RESOLVER_SEARCH_CONCURRENCY` below 1, one way to make the
  prefetch fail, is now rejected when settings load.
- When the resolver fallback (`BIBR_RESOLVER_FALLBACK_SOURCES`) reached its
  deadline it discarded every search that had already answered. Each
  reference's result is now applied as it arrives, the deadline cancels only
  the searches still outstanding, and the warning says how many were left.
- A resolver that answered `/health` with JSON other than an object
  (`["ok"]`) failed the paper's whole reference enrichment, and one fallback
  candidate with `"authors": null` stopped the fallback for every remaining
  reference. Such a health answer now means unhealthy, a non-object `/works`
  answer is a miss, malformed authors count as none, and an error on one
  reference costs only that reference.
- A matched Crossref monograph, edited or reference book, book part, report
  component or database came back with `bib_type` `other`, because
  `migrate_bib_type` knew only the BibTeX names and a few Crossref ones.
  `consolidate="replace"` then overwrote a printed `book` with it. These
  Crossref types now map to `book`, `book_chapter`, `report` and `dataset`, a
  match's `other` still fills a missing type but never replaces a printed one,
  and a type that is not a string maps to `other` instead of raising.
- Resuming a `bibr batch` run now runs again the papers that failed because
  of the run or a service rather than the paper; they used to wait for
  `--retry-failed`, which also re-runs every genuine failure. A local OCR or
  LLM server that went down or could not start failed each later paper with
  the pipeline's own code (`ocr_failed`, `layout_failed`, …), and the next run
  skipped them all. Those papers are now recorded as `upstream_unavailable`,
  the code the remote executor uses for the same outage, and
  `ChewFailure.outage` tells library users the same. Papers failed with
  401/403 when the serve rejected the token are always picked up again. A
  paper that crashed, hit an outage, or ran out of remote transient retries
  is picked up again until it has failed that way three times, since the
  cause can still be the paper (a prompt that brings the LLM server down, a
  model reply the serve reports as a 502); after that it waits for
  `--retry-failed`, so a batch still finishes. Timeouts are not picked up: a
  paper can be too slow on its own.
- An OCR server that stopped answering mid-file left the regions it refused
  blank with a warning, so the file failed as `ocr_mostly_failed`, which
  resume skipped, or passed with text missing. A region or page whose OCR
  request was refused or dropped once the retries ran out now fails the file
  as an outage, as an `UpstreamServiceError` from the OCR service already did.
  A busy answer (429, 502, 503) still leaves only that region blank, with a
  warning.
- A crash in one chunk no longer fails every paper in it. `bibr.chew()` on a
  list or directory lost every result when any chunk raised, and `bibr batch`
  recorded the whole chunk as `chunk_error`, which resume then skipped. The
  papers a crashed chunk left unfinished now run again one by one, with the
  crashed chunk's pages released first, and only a paper that crashes on its
  own fails with `chunk_error`.
- A job the serve failed with 504 (`PIPELINE_TIMEOUT`) was treated as an OCR/LLM
  outage: it was resubmitted up to `--retries` times, each run cost a full
  timeout of a serve slot, in-flight shrank each time, and the paper was
  recorded as `upstream_unavailable`. It is now retried once without shrinking
  in-flight and then recorded as `pipeline_timeout`, and "timed out" in a
  failed job's text no longer marks it as an outage.
- Adding a file to a `bibr batch` input set could rename a paper already
  processed. Ids were disambiguated only within one run, so a second
  `paper.pdf` turned the existing `paper` into `paper-<sha8>`: both files were
  processed again, and the stale `paper.json` stayed in the ledger and the
  tables as a third paper. A file now keeps the id the ledger recorded for its
  path, and only the newcomer gets a suffix. An input named `run_info` gets
  one too; its export used to replace `run_info.json` mid-run and was then
  overwritten by it, while the ledger said `ok`. `bibr.chew()` on a list or
  directory gives stem collisions the same `<stem>-<sha8>` ids, where all of
  them got the bare stem and `bibr.write_tables()` refused the batch.
- A `bibr batch` run killed mid-write (out of memory, a full disk) left the
  ledger's last line without a newline, and the next run's first record was
  glued onto it and lost, so that paper ran again. The first record of a run
  now starts on a line of its own.
- `bibr batch` rebuilt no Parquet tables at all once its out dir held an export
  of an older schema major, as after resuming a 0.5.x run with 12.0: the whole
  rebuild failed on every later run. Such exports are now left out of the
  tables with a warning.
- Ctrl-C during `Chewer.chew()`, which `bibr batch` uses locally, left the call
  running on the Chewer's event loop, and `close()` then resumed it alongside
  the teardown, where it could start an OCR server after the OCR shutdown had
  run. The Chewer now drives its own loop through `asyncio.Runner`, so Ctrl-C
  cancels the call and waits for it to unwind before anything is closed; the
  thread's current event loop is left alone.
- `bibr.write_tables()` names the input files behind a duplicate `paper_id`,
  not the `paper_id` twice.
- llama.cpp server: an explicit `LLM_MAX_TOKENS`/`LLM_MAX_INPUT_CHARS`/
  `LLM_REF_SEG_WINDOW_CHARS` is kept with a warning, while unset values
  scale with `LLM_LLAMA_CPP_CONTEXT_SIZE`.
- llama.cpp server: `*_LLAMA_CPP_EXTRA_ARGS` documents the separate-token
  form (`--flag value`, not `--flag=value`) and names the setting on bad
  quoting, and `-hfr` joins the `--hf-repo` aliases for the
  identity-override check.
- llama.cpp server: startup failures report the END of the stderr tail, and
  the conservative-args retry fires only on argument-parse errors (unknown
  flags and rejected flag values) — load and OOM failures fail fast. A
  `/health` 200 is accepted only if the
  process is still alive after a short grace period, so a port-racing
  sibling's server is not mistaken for ours.
- llama.cpp server: Ctrl-C during startup shuts down the child instead of
  orphaning it; `--parallel N` is parsed for any N.
- llmster: an `lms` timeout names the subcommand that timed out, and the
  `load` hint suggests `LLM_LLMSTER_CONTEXT_LENGTH`. Reusing a pre-loaded
  identifier validates it still serves that model. Unset `LLM_TIMEOUT_SECONDS`,
  `LLM_MAX_CONCURRENCY` and `LLM_RATE_LIMIT_RPM` are raised to 300 s, 1 and
  600 for the loopback server, matching the other local backends.
- vLLM LLM server: readiness needs a second agreeing `/health` 200 after a
  grace period, and startup failures report the END of the stderr tail.
- vllm-mlx OCR server: Ctrl-C during startup shuts down the child, matching
  the other managed servers; startup failures report the END of the stderr
  tail, as does the paddle vLLM OCR server.
- Ctrl-C or task cancellation while a managed local server is still starting
  now stops the startup wait at once and shuts the half-started server down,
  usually within a couple of seconds. Startup used to run its wait to the end
  first, which on a first-run model download meant the whole startup timeout:
  600 s for llama.cpp, vLLM, Rapid-MLX and MLX-VLM, 900 s for the Paddle vLLM
  OCR server and 180 s for vllm-mlx. This covers every managed runtime with a
  startup health loop, in both the LLM and OCR roles, a preloaded OCR server,
  and OCR shutdown while a preload nobody collected is still starting.
  llmster's `lms` commands keep their own 120 s timeout.
- Rapid-MLX LLM setup raises unset `LLM_RATE_LIMIT_RPM` for the loopback
  server like the other local backends.
- Rapid-MLX OCR: a failed engine restart no longer discards the region that
  triggered it — the caller gets its own transcription, and the restart
  error surfaces on the next request where the generation is retried.
  Callers parked on the recycle drain retry the failed restart once, and
  get an `UpstreamServiceError` naming the failure instead of a bare
  assert when the retry fails too, and replacing a dead generation
  shuts down its HTTP pool and handles first.
- `resolve_llm_backend` accepts the pipeline's settings when checking
  rapid-mlx availability instead of only the global snapshot.
- Cloud vision OCR: `settings.llm.api_key` is only forwarded to a vision
  provider when it is a real key for the same provider and the LLM is not
  pointed at another endpoint — cross-provider keys, managed-local
  placeholders and a set `llm.base_url` fall through to the provider's own
  key or SDK env fallback. The plain-HTTP refusal for a public vision
  endpoint now also covers that fallback: an `OPENAI_API_KEY` the OpenAI SDK
  would send is refused like a forwarded LLM key. Cloud vision backends
  (`gemini`, `openai`, `anthropic`) are no longer torn down between chunks:
  there are no local weights to reclaim.
- Rate limiter: the strict-interval Redis Lua script works in whole
  milliseconds (Redis truncates a Lua number reply to an integer, so a
  fractional-second wait became 0), and the key TTL spans the queued
  horizon so concurrent sleepers do not lose their place; the sliding
  window quantizes to the same. The strict-interval key is now
  `rate_limit:<resource>:next_allowed_ms`: it stores epoch milliseconds
  while older releases stored epoch seconds under `next_allowed`, so the
  two never read each other's values when old and new processes share one
  Redis.
- Circuit breaker: a waiter that times out no longer forces the breaker
  back to OPEN under a still-running probe — only the probe's completion
  owns the transition (a provably dead probe still fails fast).
- Batch manifests: `content_sha256` streams inputs in 1 MiB chunks instead
  of loading whole files. Validation still recomputes the hash for bytes
  entering the pipeline, so the up-front manifest pass remains for now.
- Layout preprocessing threads the resize column pass in row blocks; output
  is bit-identical to the serial loop. The OOM batch-halving retry restores
  torch.compile padding afterwards instead of leaving it disabled.

- Front matter no longer abstains (`VAL_METADATA_MULTI_ITEM`, no title, authors
  or abstract) on a paper whose first pages print its record twice or whose
  furniture starts a second block. Any second block with a byline, a DOI or
  abstract text used to block selection, even a publisher cover page, a
  repository landing page, a citation box, a translated title and abstract, an
  email list, a date line or an "article info" sidebar. Where that check
  abstains, bibr now compares what each block prints about its paper: the DOI
  (exactly), the title, and for a title in another language or script the
  authors' surnames (all of them, or at least two). It selects the paper's own
  record when all records agree and prefers the article's title page over a
  cover page or citation box. The selected block must print a byline, and the
  parser's detected title must belong to the selected paper or a translation of
  it. Records that disagree still abstain, and so does a DOI shared by two
  different titles, so compiled abstract books and proceedings pages still fail
  closed. Pages the old check resolved are selected exactly as before.
- Front matter no longer abstains on a paper whose only record sits beside
  headings that print nothing a record prints: the heading of a committee's
  member list pages after the title, a numbered outline, or the first body
  heading of an old article. Their capitals or punctuation read as a byline, so
  each started a second block, and the record-agreement check then abstained
  because the page's one record printed no typed byline or no abstract or DOI.
  A record whose every other block has no byline, abstract, DOI or cover line
  is now selected as the page's only block would be. A second block with any
  of these still competes, so multi-item pages keep abstaining. Such a record
  is read without a download cover page printed ahead of its title page
  ("This article was downloaded by", "PLEASE SCROLL DOWN FOR ARTICLE"), whose
  stamp, disclaimer and publisher address would otherwise be read as the
  article's date, abstract and affiliation.
- Front matter no longer abstains on a multilingual article whose translated
  title and abstract sit under a layout title of their own, with no byline or
  DOI, after the complete original record. A record in another language
  needed a byline naming the same authors to be linked, so the article and its
  translation stayed unlinked. A byline-less translation is now linked when its
  abstract prints exactly the figures of the record's abstract (years, counts,
  percentages; not list numbers or the digits of a name such as COVID-19) and
  they are distinctive: three figures, two with a count or measure among them,
  or two years that abstracts in three languages print. Other figures, fewer,
  or two years in only two languages keep the page abstaining, as does a
  translation without figures.
- Front matter no longer abstains with no candidate at all on a short paper
  whose title is the header of its only body section and whose byline is that
  section's first row, when the section classifier types the section as body
  text (an introduction). Where no row reaches front matter, the first page
  opens with that section, its header is title-shaped and its first row (on
  the first page, at most 300 characters) prints a capitalized name and an
  initial, an affiliation superscript or an affiliation, the section is now
  read as untyped front matter. Pages with any candidate are unaffected.
- Front matter no longer abstains on a bilingual article whose title page
  prints the title in capitals twice, in the original language directly above
  its translation, with the byline below. The commas in the upper title read
  as a proceedings row (title followed by authors), so it started a block of
  its own, cut away from the byline, and the article's records stayed
  unlinked. An uppercase title that prints no names after it, directly above
  a title in another language on the same page, now joins the record below.
  Stacked titles in one language, and proceedings rows that print names after
  the title, keep their own block.
- Front matter no longer abstains on an article that prints its author's name
  alone on a row above the title, with no initial or affiliation mark, when
  its translated record elsewhere shares the DOI. The name had no byline
  shape, so the article's own record counted as having no byline and was not
  selected. A bare name row of two to four capitalized words now counts as the
  byline when the same page's copyright line ("© O. Example, 2024") names a
  person, with an initial, of the same surname. A row the copyright line does
  not name, or a publisher's copyright line, keeps the page abstaining.
- A failed LLM call now says how it failed. Every LLM task raised a bare
  `UpstreamServiceError` ("Failed to extract …") without its cause, and serve
  answered all of them with 502, so a response truncated at the token limit
  or rejected by schema validation, which fails the same way on every retry,
  looked like an outage and `bibr batch --remote` resubmitted the paper up to
  four times. The call now raises an `LlmCallError` subclass
  (`LlmTruncatedError`, `LlmInvalidOutputError`, `LlmTimeoutError`,
  `LlmServiceError`, `LlmRejectedError`), still an `UpstreamServiceError`, with
  an `error_code` (`llm_truncated`, `llm_invalid_output`, `llm_timeout`,
  `llm_failed`) and a bounded cause in the message: the error class and HTTP
  status, never the provider's error text, and for invalid output the error
  locations only, never the model's text. Serve answers a
  truncated or invalid response with 422 and its code, and keeps 502, now with
  the code, for the others. A post-parse failure caused by an LLM error
  records that code instead of `extraction_failed`. `LlmUnreachableError`, an
  `LlmServiceError`, marks a service that could not be reached at all (a
  refused, dropped or never-accepted connection, or an open circuit breaker),
  the same failures the batch resume's service-outage rule names, and that
  rule now counts it as an outage, so a resumed batch runs such a paper again.
- A truncated or invalid title/keywords response no longer fails the paper.
  That call is the anchor of the record, so its failure cancelled the
  reference task and the file ended with no export, losing references,
  authors and DOI that were already extracted. Its fields (title, abstract,
  keywords and the journal, date and license fields) now stay empty, the
  layout fallbacks fill title and abstract as they do for any null model
  title, and the export carries a blocking `VAL_METADATA_FIELD_FAILED` error
  naming the failed fields and the error code. Blocking, like
  `VAL_REFERENCES_INCOMPLETE`: the record is written but not promotable, so a
  checkpointed `bibr chew -o` run routes it to `_quarantine/blocked/` and
  keeps it retryable. The same applies to the merged core call
  (`LLM_MERGED_CORE_METADATA`), whose failure marks every core field. A
  timeout, a 429/5xx, a transport failure, a rejected request, a blank or
  aborted completion (`llm_failed`, even when the unconstrained recovery of a
  decoder abort then fails validation) or an unrecognized error still fails
  the paper, since a retry can complete it, and so does a truncated title
  response when another core call failed for such a reason. After a failed title call the trained paper classifier is
  skipped rather than run on empty input. Before giving up, the title/keywords
  call now recovers a finished response that failed validation only for
  invalid backslash escapes (LaTeX in the abstract, up to 128 of them) or
  explanatory prose around one JSON fence; it never completes truncated JSON
  or takes a nested value (from draft PR #8). A repaired response adds a
  non-blocking `LLM_RESPONSE_REPAIRED` warning naming the call and the repair.
- One bad file no longer kills its chunk or the rest of a batch. The stage
  contract says a stage records a per-file error and never raises, but a
  failing sentence-segmenter load, an exception in the identity stage or a
  failed classifier startup escaped the stage, and the library's batch loop
  (`bibr.chew(list)`, `bibr batch`) then abandoned every later chunk. The
  segmenter failure now fails the chunk's files with `parse_failed`, an
  identity failure fails only its file (`identity_failed`), and a classifier
  startup failure is logged while papers fall back as they do when the
  trained classifiers do not answer.
- A page too large for the render budget no longer fails its paper. Layout
  rendered every page at one DPI and refused a page above
  `LAYOUT_MAX_RENDER_PIXELS` or `LAYOUT_MAX_RENDER_DIMENSION`, so a 2420×3205 pt
  poster page (59.9 MP at 200 DPI) failed the whole paper as `layout_failed`.
  That page now renders at the largest DPI that fits (129 DPI for the poster),
  down to 24, and the export carries a `PAGE_DPI_REDUCED` warning naming the
  page and DPI; other pages keep the configured DPI. The floor is low because
  only a page that is huge in PDF points needs it, and its text is as large: a
  scan stored at eight times its paper size needs 64 DPI, and the largest page
  PDF allows fits the default budget at 25. Layout boxes, OCR and
  figure crops, native-text lookups and exported coordinates are all
  normalized by the rendered image's own size or measured in PDF points, so
  they stay in place on a reduced page. A page that does not fit even at 24 DPI
  is still refused.
- Fallbacks that used to leave only a log line now leave a warning in
  `extraction.warnings`, its message starting with the error code (for
  example `llm_timeout: …`); the extracted values are unchanged:
  `RESEARCH_INTEGRITY_LLM_FAILED` (structured funding, author roles and
  affiliation parts missing), `SECTION_CLASSIFIER_LLM_FAILED`,
  `IMPLICIT_SECTIONS_LLM_FAILED`, `CITATION_LLM_FAILED` (the unresolved
  tier-3 candidates also carry `llm_failed:<code>` in the citation receipt's
  rejection reasons), `AUTHORS_LLM_FAILED`, `PAPER_CLASSIFICATION_FAILED`,
  `REF_SECTION_NOT_FOUND` (the reference list is empty because no reference
  section was found), `REF_SECTION_INFERRED` (the last unclassified section
  was taken as the reference list), and `ROR_MATCHING_FAILED` (a ROR HTTP error,
  transport failure or rate-limit backoff, which read as "no match").
  `EQUATION_LLM_FALLBACK_FAILED` could not fire for an LLM failure; it now
  reports how many fallback batches failed and why. A salvaged author list
  says so: `AUTHORS_TRUNCATED` when the response hit the token limit,
  `AUTHORS_PARTIAL` when it failed validation and only the leading authors
  validated (the salvage used to report both as a truncation, in the log
  only). `PAPER_CLASSIFIER_DEGRADED` is recorded once the LLM fallback's
  outcome is known, and no longer claims the LLM classified the paper when
  that call failed too. `LLMClient.resolve_citations` and
  `extract_equations` now raise the typed error instead of returning an empty
  list; their callers degrade as before.
- A wrong-typed value in an LLM response (an abstract sent as a list of
  paragraphs, a reference `bib_type` or the keywords sent as a number) raised
  an `AttributeError` or `TypeError` from a validator, which skipped
  Instructor's re-ask and failed the call as an upstream error. The validators
  now leave such a value to the schema's type check, so it is a
  `ValidationError`: re-asked where validation re-asks are enabled (cloud
  providers by default; a custom OpenAI-compatible endpoint makes one
  attempt), and otherwise an `llm_invalid_output` failure. A falsy `bib_type`
  (`false`, `0`, `[]`) still maps to `other`.
- The NuExtract native backend's Instructor recovery request now takes its own
  rate-limit slot, as the decoder-abort recovery already did; it was a further
  physical request that the shared limiter never saw.
- Cloud OCR (`--ocr gemini|openai|anthropic`) now sees the HTTP status of a
  failed call. Instructor wraps the provider's error in its own exception,
  which carries no status, so a bad key (401/403/404) returned blank regions
  until the file failed as mostly-failed OCR instead of raising at once, and a
  429 or 5xx was never retried by bibr. The status is now read from the
  wrapped error, as the LLM client's failure classification does.
- One network blip while loading the default front-role classifier no longer
  turns it off for the rest of the process. The loader cached any load failure
  as "unavailable" and the resource manager pinned it, so after a Hub timeout a
  long-running `bibr serve` worker or `bibr batch` ran every later paper on
  front-matter heuristics alone. A network failure is now retried by the next
  paper; a missing or invalid bundle is still given up after one attempt.
- Serve no longer caches a result shaped by a failure a retry could avoid. Every
  successful response was cached for 24 hours, so one Crossref timeout, OCR
  blip or failed LLM call was replayed to every later request for the same
  PDF, including async jobs and `bibr batch --remote` re-runs. A response with
  a blocking issue other than a front-matter abstention, incomplete
  enrichment or a warning in `bibr.processing_warnings.NOT_FINAL_CODES` (OCR,
  LLM-task, enrichment and resolver failures and timeouts) is returned but not
  cached. This matters
  more now that a failed title/keywords response exports a partial record
  instead of failing.
- `bibr batch` no longer refuses PDFs on a core install for lack of OpenCV. Its
  preflight required `cv2` for every PDF and suggested `uv sync --extra ml`,
  but only the torch layout path imports cv2. A core install runs layout
  through ONNX Runtime, and `bibr chew` already accepted the same PDFs. The two
  commands now share one check. Without torch, neither needs OpenCV. With
  torch, both refuse a missing or broken `cv2` before any model loads, and
  suggest `uv sync --extra torch`, or reinstalling `opencv-python-headless`
  for a broken one. `bibr chew` on a core install also runs the local OCR
  runtime check again, as `bibr batch` does. It stops before the layout model
  loads when no local OCR runtime can start, for example `--ocr paddle-vllm`
  without an NVIDIA GPU.
- A GPU install (`onnxruntime-gpu[cuda,cudnn]`, the `gpu` extra) ran bibr's
  ONNX models on the CPU. The CUDA and cuDNN libraries those wheels install
  are found only after `onnxruntime.preload_dlls()` loads them, and bibr never
  called it, so onnxruntime could not start its CUDA provider and fell back
  to CPU. bibr now calls it before it opens a CUDA session. The logs still
  said `cuda`, because they named the device bibr asked for. The layout
  detector and sentence segmenter now log the device their session got, and
  any ONNX model that loses CUDA this way logs a warning.
- On a GPU, bibr's ONNX models held on to all the GPU memory they had ever
  used. Page batches, reference lists and section headers come in different
  sizes, and each new size added memory, so a batch run filled a 24 GB card
  after 11 papers and every later paper failed. Each ONNX Runtime run on CUDA
  now ends by freeing the memory it no longer uses (onnxruntime's arena
  shrinkage), so GPU memory follows the model calls in flight.
- The OCR disk cache key now includes the layout checkpoint (`LAYOUT_MODEL_ID`),
  the ONNX layout bundle (`LAYOUT_ONNX_MODEL_ID`, `LAYOUT_ONNX_REVISION`) and
  `ML_RUNTIME`. It held only the torch revision, so moving the ONNX bundle,
  which is what the default runtime loads, replayed the previous model's cached
  regions.
- JATS footnotes printed under a heading of their own (an `<fn-group>` inside a
  `<sec>`, as Europe PMC writes them) were dropped; they are now footnotes like
  a back-matter `<fn-group>`. A JATS footnote keeps its printed `<label>`.
- A GPU install could run bibr's ONNX models on the CPU. The core `onnxruntime`
  package and the `gpu` extra's `onnxruntime-gpu` write the same `onnxruntime/`
  directory, and `uv sync --extra gpu` writes both at once, so either build
  could end up loaded. The documented remedy, `uv pip install
  'onnxruntime-gpu[cuda,cudnn]'` after the sync, did nothing, because
  `onnxruntime-gpu` was already installed. `bibr setup` now reinstalls the
  `onnxruntime-gpu` version the sync chose, which writes the GPU build's files
  last, and checks that the GPU build is the one that loads. The install guide
  and the tester guide give the same step: `uv pip install --reinstall-package
  onnxruntime-gpu "onnxruntime-gpu[cuda,cudnn]==1.26.0"`. `onnxruntime` stays
  installed, because `uv run` reinstalls a missing one and its files would
  replace the GPU build's. When both packages are installed and the CPU build is
  the one loaded, bibr logs a warning once, with the command that fixes it.
- `bibr doctor` now reports which ONNX Runtime build loads, CPU or GPU, and its
  version. Before, it said nothing about it once torch was installed. When
  `onnxruntime-gpu` is installed but the CPU build is the one loaded, the line
  is a warning, and its hint gives the reinstall command.
- After a GPU install, a `uv sync` without `--extra gpu` uninstalls
  `onnxruntime-gpu`, which deletes the files it shares with `onnxruntime`.
  `onnxruntime` stays installed, but its package is left empty or gone. An
  empty package still imports, and the first ONNX model failed with an
  `AttributeError`. A gone one raised an `ImportError` that suggested `pip
  install onnxruntime`, which does nothing while the package counts as
  installed. bibr now raises a `ConfigurationError` for an empty package, and
  for an installed one that fails to import, an `ImportError` with the import
  error. Both give the repair, `uv pip install --python <interpreter>
  --reinstall-package onnxruntime onnxruntime==<version>` (a pinned pip
  reinstall where pip manages the environment), and tell GPU users to repeat
  the `onnxruntime-gpu` reinstall afterwards, since the repair writes the CPU
  build. `bibr doctor` fails its ONNX Runtime line with the same command, and
  names the import error when there is one.
- The demo notebooks read each section's classification score from
  `extraction.diagnostics.section_classification`; since 12.0 moved it there,
  they showed 0% for every section.
- A subtitle or a numbered series part printed on its own row under the title,
  such as "Careers in garden design" followed by "4. Planting schemes", is now
  part of the title. The metadata LLM sees both rows but often returned only the
  first, and title grounding accepted that because the first row is printed
  verbatim. When the model title is exactly the selected record's title row or
  rows, the row printed directly under them is now appended, joined with ": "
  (with a space when the title already ends in punctuation such as "?" or ":"),
  and a `VAL_TITLE_REGROUNDED` warning is added with evidence
  `reason:title_subtitle_row_dropped`. The row must be short and on the same
  page. It is left out when it reads as a byline or an extracted author's name,
  an affiliation, a date, citation or DOI line, an article-type label or section
  heading, or a parallel title in another language or script.
- A title that opens with a parenthetical, such as "(Rural) Clinics as layered
  civic organizations" or "(Re)thinking …", keeps it. The metadata LLM can read
  the parenthetical as an annotation and return only the rest of the title. Title
  grounding accepted that because the rest is still printed verbatim, and once a
  front-matter record is selected the layout title is not consulted. Grounding
  now restores the parenthetical from the selected record's printed title row
  and adds a `VAL_TITLE_REGROUNDED` warning with evidence
  `reason:title_leading_parenthetical_dropped`. Numbering such as "(1)" or
  "(iv)" and article-type labels such as "(Review)" or "(Original Article)" are
  still left out.
- A paper that prints its title in two languages, the original and then a
  translation, now gets the title printed first. The title prompts had no rule
  for parallel titles, so the metadata LLM often returned the English
  translation, or joined both versions into one title. The authors prompts had
  no such rule either, so a byline printed in two scripts could come back
  romanised, and the title and the authors could come from different language
  versions of the same front matter. The title/keywords and merged
  core-metadata prompts now ask for the version printed first, verbatim in the
  language and script it is printed in, never translated and never joined to
  the other version. A title quoted in a citation line or a running header does
  not count. The authors prompts now copy the byline printed first when it is
  printed in two scripts or languages, and never transliterate or romanise a
  name. The abstract rule is unchanged: of parallel abstracts, the printed
  English version is still preferred.
- A title that opens with a printed label, such as "Research Report: …",
  "Case report. …" or "Opinion: …", keeps it; so does a title whose label is
  printed on a row of its own ending in a colon, such as "Review:" above the
  rest of the title. The metadata LLM dropped such labels the same way it
  dropped a leading parenthetical, and grounding accepted the rest because it is
  still printed verbatim. Grounding now restores a label of up to five words
  that is set off by a colon, full stop or dash in the selected record's title
  row, and adds a `VAL_TITLE_REGROUNDED` warning with evidence
  `reason:title_leading_label_dropped`. Numbering ("1.", "IV."), field labels
  ("Title:", "Running title:"), citation lines ("To cite this article:",
  "Smith et al.:"), page furniture ("Open access") and an article-type kicker
  printed above the title without a colon are still left out, and nothing is
  restored when another title row of the record prints the title without the
  label.
- A paper deposited in HAL keeps the article's own spelling of its title when
  the archive's cover page retyped it with a line-break hyphen lost
  ("CADMIUMAND THALLIUM-CONTAINING" for the article's "CADMIUM-" over "AND
  THALLIUM-CONTAINING"). The metadata LLM copies the cover, and grounding
  accepted the copy because the cover prints it; the article's own title is
  filed with the running heads as a repeat of the cover's. When the title is
  printed on a page that carries HAL's archive notice, the next page's layout
  title is the same text once spaces and hyphens are removed, and each word
  the cover joined is one the article never prints, the article's word breaks
  are taken and a `VAL_TITLE_REGROUNDED` warning is added with evidence
  `reason:title_retyped_on_archive_cover`. A title whose letters differ from
  the article's print (a misread legacy text layer, for example) keeps the
  cover's text.
- The same repair now covers a Cairn.info distribution cover, whose text
  layer can lose one of the hyphens the article prints in a compound
  ("transférocontre-transférentielles" for the article's
  "transféro-contre-transférentielles"). A cover page is recognised by
  Cairn's "Distribution électronique Cairn.info" notice as well as HAL's, the
  article's printing may be any text block of the next page (Cairn's article
  page gives the layout title label to its rubric), and a cover word that
  keeps a hyphen of its own counts as a lost break when the article prints it
  as one word with more hyphens, each of the cover's pieces a run of the
  article's; a word the article breaks at a row end still keeps the cover's
  form.
- A title no longer ends in the marker of a note about the article ("… solid
  waste management1" over a note "1 Paper extracted from a doctoral
  dissertation", "… en el vivero¹") or in an open-review platform's status tag
  ("… [version 1; peer review: 1 approved, 2 approved with reservations]").
  The metadata LLM copies either from the title row, and grounding accepted
  the copy because the row prints it. A digit is dropped only when the
  selected record's title row prints it glued to the last word, the byline
  and affiliations do not use that number (on the title page a marker counts
  after any name or star, glued or spaced: "Li1", "Chen 1 |", "Doe a,1"), and
  the title page numbers it as a note: the first numbered note on the page
  starts with it and is not about an author (a corresponding author, an
  e-mail address, an equal contribution, an affiliation), or, for a raised
  digit only, the title page's byline markers continue right after it (title
  ¹, authors 2, 3, …); "12" can stand for notes 1 and 2. An asterisk, dagger
  or double dagger is dropped when a note on the title page starts with it,
  that note is not about an author, and the byline does not use the symbol;
  the status tag is dropped when the record prints it. Each drop adds a
  `VAL_TITLE_REGROUNDED` warning with evidence `reason:title_note_marker` or
  `reason:title_review_status_tag`. Digits that are title text stay:
  "COVID-19", "CO2", "Study 1", a digit after a word with a capital inside it
  in a title not set in capitals ("BRCA1", "TiO2", "TMPRSS2"), and a plain
  digit after a word of fewer than six letters ("Keap1"). So does a star or
  superscript after a token of fewer than three letters ("A*", "R²"), and a
  star after a word with a capital inside it ("IDA*", "SPARQL*").
- An anonymised manuscript that prints its title as a plain text row in the
  body font gets that title. No layout label, capitals or heading marks the
  row, and the front-role classifier can score it as abstract text, so the
  front matter had no title candidate at all and the paper exported none.
  When no candidate is a title, the first row of the first page now seeds
  the title if it is 4 to 30 words on at most three rows, does not end like a
  sentence or a field label, carries no evidence of anything else (only the
  classifier's abstract guess), and an "Abstract" heading follows it; the
  selected-record fallback then recovers it (`VAL_TITLE_RECOVERED`).
- The reference under-extraction warning (`REF_UNDER_EXTRACTION_SUSPECTED` in
  `extraction.warnings`) now also covers numeric citation styles. It previously
  counted only author-year citations, so a numbered paper whose reference
  region was lost to OCR was never flagged. It now also counts the distinct
  reference numbers cited by bracket and superscript markers, up to the highest
  number where at least half of 1..n are cited, and warns when fewer than half
  that many references were parsed (at least 15 cited).
- The OCR disk cache (`CACHE_OCR`, on by default in the local demo) is now keyed
  on the bibr version too, so an upgraded bibr no longer reuses rendering,
  layout, native-text and OCR bundles made by the previous release. The key
  still cannot see source changes between releases; the `CACHE_OCR` description
  now says to use a fresh `CACHE_OCR_DIR` per revision when comparing such
  changes, and to leave the cache off when timing runs.
- `replace` consolidation (`CROSSREF_CONSOLIDATE=replace`, `--consolidate=replace`,
  `Result.consolidate("replace")`) no longer overwrites printed reference fields,
  the DOI included, from a match found by bibliographic search. That search
  accepts a title similarity of 80, so a near-miss hit could rewrite a correct
  printed volume, issue or page range. A printed value is now overwritten only by
  a match that carries the reference's own printed DOI, compared
  case-insensitively. Other matches still fill empty fields, as in `fill` mode.
- Reference-segmentation training capture (`REF_TRAINING_DATA_DIR`) no longer
  mixes geometry-segmenter predictions in with LLM segmentation labels; only
  LLM output is captured. Under the default `geom` strategy, that means only
  blocks the cascade sends to the LLM; set `REF_SEG_STRATEGY=llm` to label
  every block. Records from earlier versions lack `provenance` and may contain
  geometry output; discard them or capture into a fresh directory.
- Documentation and the `ML_PAPER_CLASSIFIER_MODEL_ID` setting description no
  longer call the default paper classifier SPECTER2-based; its model card
  documents an `all-MiniLM-L6-v2` encoder. The Classifiers guide also notes that
  the model has no `corrigendum` paper-type class and predicts 32 of the 36 OECD
  subdomains.
- The documentation now describes what the release does. The README links
  GLM-OCR at `zai-org/GLM-OCR`; the `THUDM/GLM-OCR` page does not exist. The
  tester guide replaces the hosted demo, which has no address, with a link from
  whoever runs `bibr demo --share`, clones the public repository without the
  GitHub CLI or an account, and notes that Metacheck must read export schema 12
  (paper fields under `metadata`, not `info`). The Quickstart names the files
  `-o` writes next to the result and the `_quarantine/<disposition>/` folder a
  non-promotable export goes to while the command still exits 0. The
  Architecture guide says that pages past `PIPELINE_MAX_PAGES` are dropped
  without a warning, the Deployment guide no longer pins the Docker source to
  the 0.5.1 tag, and the MCP guide adds `uv add 'bibr[mcp]'` for an install
  from PyPI.
- Sentence DOI candidates in `extraction.identity.receipt` now record the layout
  region they were read from; `region_index` was previously always `null`. With
  `page`, it matches the `page` and `index` of an `extraction.regions` row: the
  region's position on that page after OCR post-processing renumbers merged
  regions. It stays `null` when no layout region is recorded for the sentence,
  or when the sentence is printed on a later page than the region that began its
  paragraph. The v11 export schema changes only by describing these fields.
- A paper whose DOI is printed only in a citation line that opens with the
  year ("2017. Proc Soc 2, 20:1-15. https://doi.org/…"), as some journals print
  it above the title, was exported with no DOI: the year was read as the number
  of a reference-list entry. Numbered entries ("12. …", "[3] …") are still
  references.
- `bibr.Result(data)` loads exports written by newer releases of the same
  major version, as the additive-only policy promises. It previously rejected
  any unknown key and any `schema_version` other than the exact one it writes.
  Unknown keys at any nesting level are now kept in `result.data` and in the
  model's `model_extra`, and enum values it does not know yet are accepted. A
  different major `schema_version` (`11.x`, `13.x`) and known fields of the
  wrong type are still rejected. What bibr writes is still validated against
  the strict models.
- Tables captioned "Table 3.1" and "Table 3.2" on adjacent pages are no
  longer merged as one table continued across pages, which appended Table
  3.2's rows to Table 3.1 and lost its caption. Only the same whole label
  continues a table.
- "Supplementary Table 4" and "Supplementary Figure 4" give one
  `supplementary` xref; they also gave a `table` or `figure` xref to the
  paper's own Table 4 or Figure 4.
- The citation linker no longer turns test statistics, equation references,
  locators and unit exponents into bibliography links. In a paper with a
  numbered reference list, the degrees of freedom in "F(3, 84) = 4.49", "t(45)
  = 2.10" or "χ 2 (6) = 22.03" linked references 3, 84, 45 and 6, as did "Eq.
  (5)", "Equation (6)" and both labels of "Eqs. (7) and (8)". A
  parenthetical group glued to a one-letter or Greek statistic symbol, or
  followed by a comparison, is no longer a citation; a bracket group needs
  both ("F[2, 9] = 5.20"). "Fig.3", "Eq.5",
  "Tab.2", "Vol.12", "No.5", "pp.14-16" and "Exp.1" are no longer flattened
  superscript citations, and no longer switch that style on in a paper that
  cites with brackets. "25 cm^{2}" and "3 g cm $ ^{3} $" linked references 2
  and 3 and lost the exponent from the text; a length unit (cm, mm, km, µm,
  nm, ft) or "ms" before a superscript now keeps it as an exponent.
- Two distant numbers in one bracket, such as "[11, 33]" or "[91, 108]", are
  citations again in a paper that cites with brackets. They were taken for a
  confidence interval and dropped with no fallback; on 973 PLOS and 1,922 PMC
  JATS articles that cost 2,608 citation links. They stay intervals in a
  paper without bracket citations and after "CI", "IQR", "range" or
  "interval".
- A superscript citation group with a number the reference parser dropped
  links its other numbers, as a bracket group does. "form^{3-5}" with
  reference 4 missing linked nothing and was flattened into "form3-5"; it now
  links 3 and 5 and the marker is removed. A number past the last reference
  still rejects the group.
- The LLM citation step no longer re-offers citations the author-year
  matcher already linked. The matcher links "In Smith (2020)"; "Smith (2020)"
  went to the LLM again, and a different answer added a second, conflicting
  link. A group such as "(Smith, 2020; Jones, 2019; Brown, 2016)" is offered
  work by work, and every reference the LLM names for one citation is kept;
  before, the unresolved works were folded into the whole group and only one
  answer survived. An answer that names several references for a citation of
  one work, such as "(Smith, 2020)", links none of them; the last one was
  kept. The LLM may break a same-surname, same-year tie only with a reference
  that carries that surname and year: it could pick any reference, and the
  receipt kept the surname and year evidence for it.
- The LLM citation step sends at most 40 citations per request, run
  concurrently within the client's `LLM_MAX_CONCURRENCY` and rate limits.
  All candidates went into one request whose answer had to fit the
  8192-token `citation_max_tokens` cap; a paper with about a hundred
  candidate citations hit the cap and got no LLM link at all. A failed
  request now loses only its own citations.
- DOCX tables get their captions: a Caption-styled paragraph directly above
  or below a table is its caption and leaves the body text, as figure
  captions do; the table had none and the caption stayed in the body. A style
  based on Caption, such as pandoc's "Table Caption" and "Image Caption",
  counts as Caption-styled for tables and figures alike.
- A PDF caption the layout model tags as a figure title that opens with
  "Table S1", "Table A1" or "Supplementary Table 2" goes to the tables; it
  found no table and fell back into the body text.
- The 0.5.0 notes said evaluation, aspect scoring and the benchmark harness share
  `metrics_version=6`. That counter belongs to an aspect scorer and a benchmark
  harness that are not part of this repository. The evaluator here,
  `evaluation/evaluate.py`, recorded `metrics_version: 4` in 0.5.0 and 0.5.1,
  and no definition changed after that until version 5 (see Changed). Full
  printed names (`authors_fullname_f1`) were already its primary author metric
  in 0.5.0, with family-name-only `authors_f1` as a diagnostic.
- Statistics in `eq[]` keep their whole printed value: `p = 2.3 × 10−5`
  exported as `p = 2.3`, `p < 1e-10` as `p < 1` (which passes a p ≤ 1 check),
  `p = 0,05` and `p=0·008` as `p = 0`, and `r = .85–.94` as `r = .85`. `rhs`
  now holds, as printed, scientific notation (also as JATS, HTML and PDF text
  layers flatten the superscript, `× 10−5` and `10 −9`, and as OCR prints it,
  `\times 10^{-5}`), decimal commas, mid-dot decimals and ranges. A comma after
  a count is no decimal comma (`n = 9,7 cells` lists two groups), and a signed
  number after a space is the next column of a table flattened to text, not
  the end of a range (`β = 0.21 −0.05 0.47` gives `β = 0.21`). A value that
  runs on into a fraction or a time (`BF10<1/3`, `t = 12:30`) is no longer
  exported cut short; a count before a slash is kept, cut at the slash
  (`n = 12/20 cells` gives `n = 12`).
- Statistic names are read whole and exported as printed. A Greek letter,
  superscript or Δ (also ∆, U+2206) belongs to the name, so `η²p = .12` and
  `η 2 p` (partial eta squared) are no longer p-values, `ΔR²` is no longer
  `R²` and `τp` no longer a p. That holds where a PDF text layer puts the
  stacked scripts on lines of their own, `η\r\n2\r\np = 0.11` (a p-value
  before) and `ηp\r\n2 = .61` (not read at all before), as the extractor now
  reads each line break as one character. `p-value` and `P value`, `χ 2` (χ²
  as text layers print it), `r(df)`, `H(df)`, `Z`, `g`, `χ²` without df,
  `90% CI`, `r s` and `rs` (Spearman) and `d z` are recognised. A subscript
  printed after a space, such as the `h` of a Holm-adjusted `p h`, is no
  longer a statistic of its own. Consumers matching `p`, `χ²` or `ηp²` have to
  fold these spellings.
- `lhs`, `df` and `rhs` in `eq[]` are exported on one line: a run of
  whitespace, line breaks included, is one space, as in the sentence text.
  PDF text layers gave the lhs `Cohen’s \r\ndz`, the df `1, \r\n19` and the rhs
  `[0.30, \r\n0.42]`.
- Statistics that share parentheses or a formula with a recognised one are no
  longer dropped: `BF10` in `(p < .001, BF10 = 12.3)`, a second count in one
  clause, `\chi^2(1)` in `$\chi^2(1) = 3.84, p = .05$`. Statistics printed
  together share a group whichever pass reads them.
- No printed statistic is exported twice. Inline LaTeX (`$t(28) = 2.10$`) and
  `Cohen's d` were exported again under a new group, while two identical
  printed values were merged into one. LaTeX comparators (`\leq`, `\geqslant`,
  `\neq`, …) are read, a LaTeX statistic splits its df, and a `$` before a
  digit is currency unless it opens math. Group ids no longer skip numbers,
  the LLM fallback continues the regex results' ids, and the broad pass no
  longer rescans a long token from each of its characters.
- `eq[]` spans no longer place a value at a longer one that begins with it
  (`n = 1` at the `n = 16` earlier in the sentence), and locate a value that
  late clean-up respaced (`10 − 6` printed as `10 −6`) and a name it printed
  without its spaces (`η p 2`, read from MathML, printed as `ηp2`). Late
  clean-up prints `\leqslant` and `\geqslant` as `≤` and `≥`, not `≤slant`.
- A supplement's DOI no longer becomes the paper's DOI (`metadata.doi`, which
  also keys self-DOI enrichment) or makes its selection abstain. APA's
  "Supplemental materials: https://doi.org/….supp", Copernicus `-supplement`,
  MDPI `/s1`, PeerJ `/supp-1`, `/fig-1` and `/table-1`, and PLOS `.s001` DOIs
  are now components, like PLOS figure and table DOIs.
- BMJ articles from 2013 and 2014 (`10.1136/bmj.f1049`, `bmj.g2276`) and
  articles whose citation line names a supplement issue ("30 (Supplement 5)",
  "Volume 30, Supplement 5") were exported with no DOI, because their DOI was
  taken for a component's. A component suffix now needs PLOS's zero-padded
  number (`.g001`), and a supplement issue is not a component label.
- Preprints hosted on OSF (PsyArXiv `10.31234/osf.io/…`, SocArXiv, OSF
  Preprints) were exported with no DOI: "osf" inside the DOI marked it as a
  data deposit. Only the text around a DOI counts now. OSF project, Zenodo,
  Figshare and Dryad DOIs are still rejected by their registrant.
- A DOI that no label names the article's (a bare DOI or a doi.org link),
  printed outside the front matter and the running headers and footers, no
  longer becomes the paper's DOI unless it matches the manifest's expected DOI.
  Neither does a lone "Journal DOI". In a manuscript with no DOI of its own such
  a DOI was a cited work. When it is the only candidate, a manifest that
  requires a DOI now gets `VAL_EXPECTED_ID_MISSING`; before, the cited DOI was
  selected, and reported as `VAL_EXPECTED_ID_MISMATCH` when an expected DOI was
  given. The front matter is the title, abstract and keywords sections and
  pages 1 and 2. DOCX, ePub, HTML and JATS inputs have no pages, so for them it
  is the unclassified block before the first classified section (usually the
  Abstract), and a DOCX title page's doi.org link still names the paper.
- A DOI cited in a page-1 or page-2 footnote no longer replaces the paper's DOI
  when the running header repeats the paper's own. The conflict is reported and
  no DOI is selected.
- A JATS or HTML article's own DOI (its `article-id` or `citation_doi`) now
  wins over DOIs printed in its body text. eLife figure DOIs extend the article
  DOI with a number, so many eLife JATS and HTML files exported no DOI, and one
  a figure's.
- Wiley SICI DOIs (`10.1002/(SICI)1097-4679(199901)55:1<1::AID-JCLP1>3.0.CO;2-K`)
  were cut at the `<` when read as the paper's DOI or matched against a
  manifest's expected DOI. They are kept whole.
- A PDF whose DOI is printed only in a repository banner up the page margin
  ("… first published as 10.…/… on 1 May 1999. Downloaded from …"), or in a
  masthead line the layout did not turn into a region, was exported with no
  DOI. The identity stage now also reads the text layer of pages 1 and 2, in
  any orientation, where the parsed text does not reach, including the banner
  a publisher stamped on a scan. Invisible text (a scan's hidden OCR layer)
  is not read. A banner's "first published as" names the paper. A text-layer
  DOI printed in a reference entry, table or figure is rejected like the
  region's text.
- A footer DOI with the journal's ISSN on the next line ("…04.006" over
  "1234-5678/© 2026 The Authors") was exported with the ISSN glued on
  (`…04.0061234-5678/`). A parsed DOI that the text layer shows running from a
  line's end into the next printed field, or that ends in a slash, is now
  rejected as `line_join_overrun`, and the text layer's reading stands. A
  parsed DOI that lost its last characters gives way to the complete reading
  of its printed line.
- A DOI printed after "doi:" or "DOI" in a body page, an acknowledgment or a
  figure note outranked the paper's own DOI printed as a doi.org link on page
  1. Outside the front matter and the running headers and footers, a labelled
  DOI now ranks below every front-matter candidate. It still names the paper
  when it is the only candidate left, as in a preprint's "The present work has
  been shared as a preprint on …, doi: …"; two different ones are reported as
  `VAL_DOI_AMBIGUOUS` and no DOI is selected. A labelled DOI inside an
  author-led or numbered citation (a reference entry outside the located
  reference list, or a figure's source note citing another work) no longer
  names the paper, and neither does the tail of a reference entry split into
  a line of its own that opens with a page range, a volume or the DOI label
  ("131-138. doi: …"). A line holding nothing but the labelled DOI ("DOI: …")
  is not such a tail, so a paper's own DOI line after cover pages still names
  it. An eLife JATS or HTML file's labelled figure DOIs no longer raise
  `VAL_DOI_AMBIGUOUS` against its article-id.
- A correction notice printed "DOI of original article: …" on its first page
  and exported the corrected article's DOI as its own. That DOI is now the
  notice's parent, like a "parent article DOI".
- A reference entry under a "References" (or "Bibliography") heading that the
  section classifier left untyped counted as body text, so its labelled DOI
  could name a paper that prints none of its own. From page 3 on, the section
  header now marks the section as the reference list for the DOI choice,
  whether the page prints it or the parser made it up from the layout's
  reference label. On pages 1 and 2 the section keeps its own type: there the
  parser can head a "Cite as" box that the layout labels as reference text
  "References", and the paper's own DOI in it still names the paper.
- Standard funding wording reached neither structured funding (`funding`, and
  so `funding_match`) in the default shadow integrity-statement mode nor
  `funding_statement` in active mode: "This project has received funding from
  the European Union's Horizon 2020 …", "The research leading to these results
  has received funding …", "We gratefully acknowledge funding from …",
  "Preparation of this article was supported by …" and "The first author was
  supported by …". Their subjects were checked as if they named authors, and
  failed. A named author who "has received funding" is now matched on the name.
- Active integrity-statement mode rejected or cut short standard declarations
  under a generic heading, and the default shadow mode raised
  `VAL_STATEMENT_SUSPECT` for each. "Available upon reasonable request to the
  corresponding author" was cut after "to the". "Data and analysis scripts are
  available at …", "The datasets can be obtained from the corresponding author
  …", "… will be made available by the authors", Frontiers' "conducted in the
  absence of any commercial or financial relationships …" conflict-of-interest
  statement and "Ethical approval was received …" were rejected. The licence
  the data are made available under ("… available … under a CC BY 4.0 license"
  or "under a Creative Commons Attribution 4.0 licence") and the date an
  approval was received ended the statement as if they were publisher
  boilerplate.
- A section whose heading merely contains the word "reference", such as
  "Revealed Preferences", "Reference standard" or "Reference values", is no
  longer taken for the bibliography when no other reference section is found.
  Its prose was parsed into references and the section was exported as
  `references`. The heading fallback now needs "references", "bibliography",
  "works cited", "literature cited" or "reference list" as whole words
  ("Selected References" and "Appendix B. References" still count), or a whole
  references heading in any language the reference-line capture recognises, so
  it also finds headings it used to miss, such as "Literaturverzeichnis" or
  "Daftar Pustaka".
- When a printed "References" heading overrides the sections the classifier
  had typed `references`, each of them now gets the type its heading looks up
  to ("General Discussion" becomes `discussion`, a heading with no known alias
  `unknown`). They kept `references`, so a bibliography entry could point its
  `text_id` at a body sentence, the citation linker read the section's numbers
  as reference numbers, and the export typed a body section as references. The
  reference receipt records `classifier_references_demoted`. A second list
  keeps its type when its heading names references or looks up to them, or
  when at least half of its rows open like a dated reference entry, as under
  "Studies Included in the Meta-Analysis".
- Reference strings from a JATS `<ref-list>` are parsed as given, one per
  `<ref>`. The filter for non-reference fragments dropped short entries without
  a year (a classic such as "Aristotle. Nicomachean Ethics.", or an entry whose
  year abuts its journal name), and the merged-reference splitter cut single
  entries in two, so every later entry shifted. HTML reference lists still go
  through both, because the HTML reader also collects other lists under a
  references heading, such as page navigation.
- The merged-reference splitter no longer cuts one reference in two at a
  citation inside its title when the title opens right after that reference's
  own date ("Brown, T. (2018). Beyond Kahneman and Tversky (1979): …"), or at
  an edition number that equals the next entry number in a numbered list
  ("1. Müller A. Lehrbuch. 2. Aufl. …", and likewise "udg.", "uppl.", "ed.",
  "wyd." and similar edition words).
- The geometry segmenter's segment-count check and the layout-region
  segmentation tier count only the reference onsets on the pages of the
  located reference section. Onsets from a second list elsewhere in the PDF,
  such as a transliterated copy of the bibliography or supplementary
  references, made the check decline a correct geometry result and the region
  tier decline as well, so the list went to the LLM segmenter.
- An aggregate `reference` layout box is dropped only when the entry boxes
  inside it hold all of its text. When the layout model returned entry boxes
  for only some of the entries in it, the entries without a box of their own
  were lost from the reference list. The aggregate box now stays and the entry
  boxes it repeats are hidden instead; they still count as layout onsets. The
  texts are compared with a tolerance for OCR noise in either direction, since
  a scanned page reads the aggregate box and each entry box separately and the
  reads differ by a character here and there. Text the entry boxes lack keeps
  the aggregate box however small a share of it that text is, such as one
  entry among twelve or more, a line or a DOI. A piece under 16 letters and
  digits long, such as a page range alone on the last line of an entry, still
  passes for OCR noise and is lost when the box is dropped or emptied. This
  applies both to the OCR stage's overlap cleanup and to the PDF parser. The
  OCR stage's second cleanup, which empties a `reference` region whose text
  the page's text regions already hold, uses the same comparison. It kept a
  region whose read ran a few characters longer than the text regions' reads,
  so its entries were emitted twice, and it emptied a region holding a line
  that no text region had, such as the end of a reference continued from the
  previous page, when that line was a small share of the region's text. The
  first is now emptied and the second kept. The comparison also takes the
  same text read in another order as the same text: a PDF text layer can list
  a numbered list's labels as one column before the entries, or two entries
  the other way round from the entry boxes, and the aggregate box then stayed
  next to the entry boxes, so every entry was exported twice and the label
  column became a reference of its own. Lines holding only entry labels
  ("[12]", "(3)", "7.") are left out of the comparison.
- The page-furniture filter on the reference lines the geometry segmenter
  reads removes only lines at the top or bottom edge of a page, as it was
  documented to. It removed every line whose text, with digits masked, matched
  a line repeated at the edges of two pages, so reference text inside a page
  was dropped when the same short text also opened or closed two pages: a
  wrapped year or page range matching a page number, a wrapped "Polish)." line,
  or a reference label printed on its own line ("2." matching a "4." at the top
  of the next page).
- When implicit-section detection created an Abstract or Introduction, it
  moved every section without text of its own behind References: the root,
  the title once its text went to the new Abstract, a printed "Abstract"
  heading emptied the same way, and a numbered parent such as "2 Method"
  whose paragraphs sit in "2.1". The section sanity check reads list position
  as document position, so it then reset that printed Abstract heading to
  `unknown`, and reset References to `unknown` with score 0 whenever body
  sections now followed it in the first half of the list (reference location
  put the type back, not the score). Each new section is now inserted right
  after the section its text came from, usually the title, and no other
  section moves. Where a printed heading ("LITERATURE CITED") and the
  reference section bibr created for the rows both classify as references,
  the printed heading now comes first and keeps the type, as the tie-break by
  document order intends.
- The export placed a heading without text of its own right after the
  section with the next lower id. A "Method" heading whose subsections were
  not nested under it therefore came before the Abstract and Introduction
  that implicit-section detection cut from the title's text, since those are
  created last. It now follows the section listed before it.
- The section sanity check also counted the root and the figure, table and
  footnote sections added at the end of the list, so enough floats could
  place a terminal References section in the "first half" and reset it. Only
  body sections count now, and References is reset only when more body
  sections follow it than precede it, the threshold a paper without floats
  already had.
- The printed abstract span opened only on absolute page 1 and continued only
  onto page 2. A PDF processed with `--pages` or serve `start_page` keeps its
  absolute page numbers, and DOCX, HTML and ePub input has no pages, so none
  of them got a span: a DOCX with no model abstract exported an empty one, and
  a DOCX model abstract was flagged `VAL_ABSTRACT_SUSPECT` (`ungrounded`) even
  when it matched the printed abstract. The span now opens on the first page
  the parse saw, as the first-page abstract fallback already did, and skips
  the page test for input without pages. On the eLife HTML sample it now
  selects exactly the printed Abstract section in 841 of 984 articles, where it
  selected nothing.
- The lettered-appendix repair re-typed ordinary headings as top-level
  `appendix` sections. A run of "A. …", "B. …" headings in the last 40% of the
  section list qualified with no anchor at all, which caught the lettered
  subsections of IEEE-style papers ("IV. EXPERIMENTS", "A. Datasets", "C.
  Results") and of many regional journals ("Results and Discussion", "A. …",
  "B. …"), and a Roman "V. CONCLUSION", which reads as letter V. Any lettered
  heading after the first section typed references also qualified, so a
  Frontiers "Citation" panel above the title, or the navigation "References"
  at the top of an eLife HTML page, turned the title "A protocol for …" or
  subsections such as "A specific requirement for …" and "C. elegans strains"
  into appendices. A lettered run now needs a real anchor: an "Appendix"
  heading, which anchors only the headings after it, or the reference list
  that ends the body. That is the first section typed references after a
  body section, or the first one when no body section comes before any.
- A heading that is exactly the name of a part ("Materials and methods",
  "Experimental Section") folded under an earlier heading of the same type
  that only contains a keyword, such as the Results subsection "A neural
  implementation of oscillation" read as Methods. It became a subsection of
  that heading, and the subsections printed under it were attached to the
  part before it (Discussion, in eLife articles) and took that part's type.
  It now starts its own part and keeps its subsections. Exact names of
  subsections, such as "Study design" or "Limitations", still fold under a
  keyword part heading such as "Patients and methods" or "Discussion and
  conclusion". A part name printed as a subsection of such a heading, such as
  "Conclusions" inside "Discussion and conclusion", does start a part of its
  own. The earlier heading counts as a keyword hit only when the alias table
  typed it, which in runs with an LLM or the trained classifier happens only
  when the keyword covers most of the heading.
- On the default automatic OCR chain, a window covered entirely by native text
  stored the static fallback identity where later windows read the concrete
  runtime from. Those windows then ran a GLM engine with Paddle prompts, the
  Paddle profile and Paddle provenance, mangling HTML tables through OTSL
  decoding. The resolved identity now persists only after the engine starts,
  and a window that starts the engine adopts the runtime that actually
  started. `OcrStage` and the interleaved render/OCR stage share one identity
  state machine, and an engine-start failure fails only files still needing
  OCR instead of files already served from the OCR cache.
- Truncated Paddle tables are now retried once at a higher token budget on
  the Paddle HTTP transports (the local `paddle-*` clients and `bibr serve`)
  through one shared helper; previously only `bibr serve`
  retried. Only generations the provider cut short are retried
  (`finish_reason == "length"`, or structural truncation when no finish reason
  is reported) — a stop-terminated ragged or unterminated grid at temperature 0
  reproduces deterministically, as does a closed grid whose spans are
  malformed, so neither costs a second generation. The retry is skipped when
  the first request's table budget already meets or exceeds the recovery
  budget (for example under an `OCR_GENERATION_MAX_TOKENS` override at or
  above it), keeping the longer first output. The OCR cache key carries
  the recovery budget for the transports that run the retry, not just serve. Whitespace
  after OTSL continuation markers no longer destroys spans, stray text after
  a row terminator opens the next row, and blank table output decodes to empty
  content so the OCR success-rate gate still catches a silently degraded engine
  (blank tables are then reported only through OCR_TABLE_INCOMPLETE, no longer
  also as a parse-level OCR_TABLE_DROPPED).
- The test suite no longer depends on file order through global Settings,
  logging, network, or local-server-port state. Global Settings changes
  (including which fields count as user-set) and `bibr.*` logger levels
  are restored after every test; the section-classifier tests stub the LLM
  tier instead of calling the Gemini API; the doctor tests patch the
  helpers doctor actually calls; and the managed-server tests pass with
  bibr's default ports held. Opt-in `slow` tests under `tests/local/` skip
  those port-probe stubs and see the real server, so the vLLM integration
  test can poll a real `/health` endpoint. Tests that intentionally reach
  the network (live API and Hub downloads, including the slow extraction
  smoke test and the vLLM integration test) are marked `network` and opt
  out of the socket guard. Core CI now runs
  the default torch-free ONNX runtime (section/paper classifiers, NER parser,
  layout, and the HTTP-path no-torch check) against committed tiny bundles
  under `tests/fixtures/onnx`, regenerated by
  `scripts/generate_onnx_test_bundles.py`. The hermetic LitServe descriptor
  handoff test and the reference-geometry tests run in the default suite
  again, backed by committed synthetic fixtures
  (`scripts/generate_hermetic_test_fixtures.py`) instead of uncommitted
  corpus files.
- `bibr chew` writing JSON to stdout is now valid JSON under every console
  encoding. The startup stream setup replaced unencodable characters with
  Python escapes (`\U0001d465`), which no JSON parser accepts; the export is
  now written as UTF-8 bytes instead. File output already wrote UTF-8 and is
  unchanged.
- `bibr chew papers/ -o results/` with one paper in the directory no longer
  writes a file named `results`. A trailing slash or an existing directory in
  `-o` now means a directory even for a single resolved file, so the export
  lands as `results/<stem>.json` and a later run with the same `-o`
  writes into it again instead of crashing. A blocked `-o` is a clean exit 2
  before any model loads, and `-o` is resolved before the pipeline is
  constructed.
- The automatic-OCR dry-run line no longer reports the Paddle served-model
  alias as weights to download. For the default chain it cache-checks the
  weight repo the launcher loads, so a cached
  `PaddlePaddle/PaddleOCR-VL-1.6` renders `cached` instead of
  `will download (size unknown)`.
- A bad `--ocr-model`/`--ocr-profile` combination no longer blames `--pages`.
  Option errors from the run configuration print as `Invalid option: …` with
  exit 2 in both `chew` and `batch`.
- Per-file failure hints follow the pipeline's structured `error_code`
  instead of message substrings that never matched (or matched `rapid-mlx`
  for `api` and blamed API keys for local runtime failures).
- Building the CLI no longer needs installed package metadata. Running from
  a source tree via `PYTHONPATH` used to crash before argparse ran; the
  version now falls back to `?`, as the help screen already did.
- The batch report no longer shows a phantom `enrich_prefetch` stage share.
  That timer overlaps another stage's wall clock (the export stage already
  excludes it from `total_seconds`), but the report divided by a sum that
  included it, deflating the real stages. It now shares the export stage's
  exclusion list.
- Removed dead evaluation code with no in-repo callers: the unreferenced
  `keywords_fuzzy_f1`, `authors_count_ratio` and `authors_order_score`
  helpers, and the opposite-contract `validation_metrics.keywords_f1`
  duplicate (the harness's `evaluate.keywords_f1` is the one scored). The
  `title_soft_containment` docstring no longer promises a per-paper aggregate
  that was never emitted.
- Reference matching in the evaluator now runs once per paper instead of three
  times: one shared `match_references` pass feeds `ref_matching_f1`,
  `ref_field_scores` and `ref_field_counts`, and the gold-field predicates
  live in a single table that the per-pair loop gates on, instead of two
  copies that had to stay in lockstep. Scores are unchanged: re-scoring stored
  evaluation runs gives identical metrics, about three times faster.
- The abstract ROUGE-L length now comes from rapidfuzz's bit-parallel LCS
  instead of the pure-Python table — same value, roughly three orders of
  magnitude faster on long abstracts.
- Input validation no longer rejects readable files. A password-protected DOCX
  is reported as password-protected instead of corrupted: the CFB check
  searched for an ASCII `EncryptedPackage` stream name that real files store as
  UTF-16LE. A PDF that pypdfium2 opens is no longer rejected for bytes before
  `%PDF-` or data after `%%EOF`; the reader's open verdict is the corruption
  verdict, with the byte heuristics kept as a fallback. A PMC efetch download
  (`<pmc-articleset>` wrapping exactly one `<article>`) validates and parses;
  multi-article sets are still rejected, with a message naming the count. All
  3,927 PMC/eLife/PLOS corpus files validate exactly as before.
- One stale PDF bookmark no longer discards the whole outline; entries whose
  destination lies past the last page keep their title with no resolvable page.
  An ePub with one missing spine file now exports its readable chapters instead
  of failing, failing only when no spine member is readable, and each skipped
  chapter is recorded as an `EPUB_SPINE_MEMBER_SKIPPED` entry in
  `extraction.warnings` instead of vanishing silently. An over-cap or
  corrupt spine member still rejects the book. `dc:identifier` values in
  `doi:`, `urn:doi:` and `https://doi.org/` form are recognised as DOIs
  alongside bare `10.` strings.
- The export gate's `VAL_EMPTY_EQ` now fires on a blank `lhs` or a blank
  `rhs`, the shape a null equation side ships as, instead of only on an
  all-blank row the exporter cannot produce. A link dropped from the export as
  malformed is recorded as a `URL_MALFORMED_DROPPED` entry in
  `extraction.warnings` instead of vanishing silently. `VAL_DANGLING_REF` now
  covers `xref`/`url`/`eq` text ids, affiliation author ids, the three match
  tables and the `extraction` id lists, and a new `VAL_DUPLICATE_PK` flags
  repeated primary keys. The all-blank shape the old check fired on still
  fires; nothing previously flagged goes quiet.
- Impossible printed dates such as `31 April 2020` no longer export as
  `published_date: '2020-04-31'`; the value falls back to `YYYY-MM`. Valid
  dates, leap days included, are unchanged.
- A checkpointed (`-o`) export now consolidates like the unsinked export (so
  the `CONSOLIDATE_WITHOUT_ENRICHMENT` warning reaches the file, and the file
  is rewritten only when consolidation ran) and replays the enriched run's
  `extraction.timings`, so the `enrich` stage time is reported on both paths.
- Anthropic thinking budgets no longer produce requests the API rejects
  with a 400. With `LLM_THINKING_BUDGET` set, a task cap sends thinking only
  when it leaves at least 1024 tokens above the budget for the answer;
  smaller caps run without thinking at temperature 0. Budgets below the 1024
  minimum are raised to it and logged.
- `bibr mcp` chew tools report failure causes again: `chew_paper` and
  `chew_url` wrap non-`BibrError` failures in a `ToolError` carrying the
  exception type and a secret-scrubbed message with the file name only,
  never the full path or URL, instead of the detail-less "Error executing
  tool". `BibrError` messages are scrubbed the same way, and `chew_url`
  reports the downloaded file name rather than the URL.
- `bibr mcp` without cloud credentials prints the one-line missing-key
  message and exits 1 instead of dumping a traceback. Only the startup
  credential check is reported that way; a `ValueError` from the running
  server session keeps its traceback, and `bibr.chew()`/`Chewer` still raise
  the provider's `ValueError`.
- The offline batch docs no longer claim batch runs prefill the LLM
  response cache: nothing writes it, so `CACHE_LLM` serves live runs only.
- The Crossref bulk DOI prefetch sends no request and seeds nothing when
  both cache tiers are disabled, and leaves comma-bearing DOIs to their
  individual lookup instead of failing the whole chunk's filter.
- `CACHE_TTL_SECONDS=0` (or negative) now means "no expiry" instead of
  failing every Redis SET with "invalid expire time" and silently
  disabling the result cache.
- `dir(bibr)` lists the lazy public API (`chew`, `Chewer`, `Result`,
  `write_tables`, ...) without importing it, and `Result` answers the
  plural table aliases (`figures`, `tables`, `affiliations`, `urls`,
  `equations`).
- Constructing a pipeline with `FIG_EXTRACT=meta` logs the documented
  "not implemented" warning instead of passing silently.
- `bibr serve` cache-miss waiters no longer give up after a flat 10 seconds and
  pay for a duplicate extraction. Unless the operator set an explicit wait, the
  wait budget now follows the pipeline timeout, and a waiter whose owner's
  lease disappears re-reads the cache once before falling back (the owner's
  publish may have landed between the waiter's read and its lease check) and
  otherwise takes over only after atomically acquiring the lease, so exactly
  one waiter extracts instead of every waiter at once.
- `bibr serve` `/ready` accepts baked-in local-path classifier models (it used
  to report them degraded without ever checking the directory): a local
  directory counts as present when the configured runtime could load from
  it (the ONNX bundle is required only for `ML_RUNTIME=onnx`), re-checks
  a failed classifier verdict after a bounded
  interval instead of caching it forever, and still loads no model on the
  request path. It also probes the OCR server's `/v1/models` for the
  served-model alias the backend will ask for, so a healthy `/health` with
  the wrong models listed no longer reads ready; a 401 there is reported as
  unauthorized (check the key), not as a missing model. The backend's startup
  wait remembers the last non-200 status for the same reason, cleared by any
  later 200.
- `bibr serve` keeps a failed `serve-http` OCR backend — one that owns a
  cross-request readiness cooldown — instead of discarding it, so the
  backend's own cooldown fail-fasts later requests instead of every request
  paying a full poll. The published instance is never shut down. Clients
  without such a cooldown are still discarded on failure.
- On the `/papers/extract` and `/jobs` routes, `bibr serve` extraction
  metering records now carry the `request_id` of the request that submitted
  them (and the `job_id` for async jobs), so the worker-side `extract`
  record joins back to the API-side request record.
  Unhandled route failures also emit their request record with status 500
  before the 500 response is built; the 500 body itself is unchanged.
- The served-model choice for HTTP OCR endpoints now lives in one place. With
  `OCR_PROFILE=paddle`, `bibr serve` asked the server for `glm-ocr` while its
  own identity said `paddle-ocr-vl-1.6`; candidates, static identity, serve
  defaults and `--dry-run` now agree on the paddle alias, and the dry-run
  preview prints the resolved alias.
- The author-email harvester no longer hands an unrelated nearby address to an
  author with no email. Ranked candidates pass the gate first, so a
  lower-ranked candidate whose local part names the author wins over a nearer
  one it does not name; a candidate is assigned only when the address sits on
  a correspondence-marker line, its local part names the author (family or
  given token, covering forms like `bathri@` for Bathrinath, plus a 2-letter
  family name leading the address, as in `lixh@` for Xiaohong Li), or the
  surname is printed in the same sentence. The single-corresponding-author
  elimination fallback accepts a correspondence marker in the window, or a
  PLOS-style `* E-mail:` line, only when no sentence pairs the marker with an
  explicit address — those pairings are exhaustive. An editorial-office or
  affiliation address printed before the real one is therefore skipped,
  leaving the author empty for their own address instead of consuming them
  with someone else's. On the JATS benchmark (3,617 gold addresses) this
  assigns more addresses correctly than before (3,299 vs 3,287) with fewer
  misassignments (38 vs 82); the addresses it newly leaves empty are opaque
  ones with no textual link to any name (initials, numbers, transliterations
  the harvester cannot match), which are left empty rather than guessed.
- A `Published by ...` / `Published under ...` line no longer blocks
  publication-date refinement for the whole record. Those tails carry no date,
  so the label is skipped and scanning continues; only a date-like tail that
  fails to parse still marks the record ambiguous. A history label mid-line
  after prose is still ignored, and already-full dates are untouched.
- The trained paper classifier no longer runs on an empty title+abstract. With
  no signal the model returns a training-prior artifact, so the extractor
  skips it and takes the LLM path with the full classification text. Skipping
  is missing input, not an outage, so no `PAPER_CLASSIFIER_DEGRADED` warning
  is recorded.
- Bare OECD L1 short forms an LLM may return now validate: `Humanities`,
  `Engineering`, `Medicine`, `Agriculture` (plus `Agricultural Sciences` and
  `Medical Sciences`) canonicalize through the shared token-set matcher and a
  two-entry synonym map, instead of dropping to empty. A string naming two
  domains at once (`Humanities and Social Sciences`) stays empty instead of
  resolving to one of them. Every other observed label string maps exactly
  as before.
- Equation cross-references no longer fire on unit spellings or software
  names. A hyphen before a lowercase short form kills `CO2-eq.` matches while
  a hyphen before longhand `Equation` still reads as a range dash (`Equation
  5-Equation 7` keeps both halves), a `%` directly trailing the number kills
  shares like `eq. (39.1%)`, and an all-caps `EQS` with no period is dropped
  as the SEM package's name, dotted or not (`EQS 6.1`, `EQS 6`). Bare printed
  forms (`eq 5`, `eqs 4 and 8`, `Eq (1)`) and dotted ids (`Eq. (2.3)`) still
  match. Equation and section recall against the JATS corpora's gold links
  is unchanged. Per-number expansion of ranges
  (`Eqs. 1-5` stays five rows) and the first-number-only section rows are
  untouched, as is the reversed-range policy (`5-3` yields no rows), which is
  now documented on `_expand_nums`.
- `bibr setup` writes a retried cloud API key back to `.env` instead of
  keeping it in memory. When the connection test failed and a different key
  passed, setup finished "successfully" with the old key in the file, so the
  next run failed the same way. The corrected key is merged unless the save
  step was skipped, and a skipped save stays skipped.
- `bibr setup` no longer runs `uv add` in a project it does not belong to.
  From a source checkout it still uses `uv sync --inexact --extra=…`, and after
  `uv add bibr` it still uses `uv add` — but only when bibr runs from that
  project's own environment. Anywhere else it installs with
  `uv pip install --python <the running interpreter>`, so the extras land in
  the interpreter setup runs on instead of whichever `uv` happens to find.
- `bibr setup --advanced` honours a step-1 ml decline in step 4. Declining
  the `ml` extra used to install it anyway in step 4, without asking, and a
  failed install exited before `.env` was written; now that decline stands
  and step 4 prints a one-line hint with the command that adds it later.
  Accepting `ml` in step 1 still installs it there.
- The setup wizard no longer lets Rich markup in errors eat its own output.
  Dynamic text (exceptions, `uv`/smoke-test detail) is escaped before
  printing, so a hint such as `pip install 'bibr[torch]'` prints in full; a
  startup failure caused by a `ConfigurationError` (which `chew()` reports
  wrapped in a `ProcessingError`) prints once instead of twice.
- `bibr setup` now offers the LLM connection test for the private-server
  tier too, matching the cloud fallback: the URL, key and model were just
  collected either way.
- `bibr batch` re-downloads a finished result that fails to download
  instead of re-submitting the paper. A reset connection on
  `/papers/jobs/{id}/result` is retried against the same job before the
  resubmit fallback runs, and the input file is read once: the ledger sha256
  comes from the uploaded bytes. The outcome ledger now carries the
  documented `n_validation_errors` and `n_validation_warnings` counts, which
  `summarize_export` computed but the ledger dropped.
- `bibr batch` only reads manifest-like files as manifests (`.txt`, `.lst`,
  `.list`, `.manifest`, or no extension). Any other explicit file (a stray
  `.doc`, a `.md`, an `.nxml` from a shell glob) is reported as unsupported
  and skipped instead of being read line by line as paths — on real data an
  `.nxml`'s XML lines became "missing" entries and over-long lines crashed
  discovery with `OSError`. An unreadable manifest-like file names itself in
  `unreadable` instead of raising a bare codec error.
- `bibr export tables` converts rows from the validated 12.x model instead
  of the raw payload, so a value lax validation coerces (a `"2"` page
  number) no longer crashes the Parquet write with `ArrowInvalid` after
  validation passed. A residual failure names the table and the buffered
  papers (an in-memory export, and any per-paper conversion failure, by its
  `paper_id`) instead
  of only the Arrow type error. A non-bibr export that omits a defaulted key
  takes the model default instead of null (an omitted `author.role` writes
  `[]`). Clean-corpus output is unchanged: all 25 tables are byte-identical
  before and after.
- The NuExtract native client builds each response model's contract once
  and shares it: one `create()` call built it twice (request kwargs, then
  parse), and every call rebuilt it from scratch. Contracts are memoized per
  model with independent copies per caller, the recorded wire-shape check
  runs once at build, and hand-assembled contracts still pay the per-parse
  check. The built contract is unchanged.
- The byline check that reports authors missing from the extracted list
  (`VAL_AUTHOR_MISSING`) read a byline joined with French "et", Dutch "en",
  German "und", Danish or Norwegian "og", Swedish "och" or Indonesian "dan"
  as one fewer name than it prints. It split names only on ";", "&" and
  "and". Spanish "y", Portuguese and Italian "e", and Catalan and Polish "i"
  also separate two names now, but only in lower case and only when the words
  on both sides are full names of two or more words, so one person's two
  surnames, as in "Ramón y Cajal", stay together.
- A translator credited under the byline, as in "Traducido del inglés por …",
  "Translated by …" or "Übersetzt von …", was extracted as an author. A name
  printed only right after such a credit in the front matter is now dropped
  from the author list, with a `VAL_AUTHOR_TRANSLATOR_DROPPED` warning
  (evidence `reason:translator_credit`). A translator who is also printed in
  the byline stays.
- When a PDF positions a word instead of printing a space before it, the text
  layer glues the two together, and a byline such as "Kerem B.Yalcin, Selin
  DenizAksoy" came back with family names "B.Yalcin" and "DenizAksoy". Initials
  glued to the family name now move back to the given name. A family name
  joined at a lower-to-upper case step is split, and its first part moved to
  the given name, when the paper prints the spaced form elsewhere, for example
  in its contribution statement. Both repairs add a
  `VAL_AUTHOR_PARTITION_REPAIRED` warning with evidence
  `reason:glued_family_name`. Author grounding also reads such a join as two
  words, so a correctly spaced name still matches the glued byline, while
  surname prefixes such as "McDonald" or "DeKay" stay one word.
- The metadata LLM can romanise a byline printed in another script, returning
  "N. O. Petrova" for a Cyrillic byline, even though it is asked for verbatim
  names. When every extracted name is in a script the selected byline barely
  uses (under a fifth of its letters, ignoring email addresses and URLs) and
  none of them is printed in the extraction context, the list is now
  discarded like a fabricated one: `VAL_AUTHOR_FABRICATED` with evidence
  `reason:authors_script_mismatch`, then the empty-author recovery retries
  against the byline alone. Papers that also print the romanised names keep
  them.
- PDF paragraphs that run across a page break no longer split in two when a
  footnote or a figure intervenes. A join across such a region (or a heading
  demoted to body text) needs a lowercase continuation on the same or the
  next page, from a body-width row that does not end in a URL, so
  front-matter rows and list items are not glued to what follows. A
  footnote's xref anchors to the joined sentence printed on the note's page,
  never to text printed after the note, such as a caption replayed from the
  next page.
  A paragraph ending in a closing quote or a footnote superscript, or in a
  bare URL followed by a capitalised row, is no longer glued to the next
  one. Repeated mid-column body text ("where", "(TIF)") is no longer demoted
  as a running header: only a repeated line in the margin band, or a block of
  repeated rows such as a reprinted chart legend, is. On a sliced front page
  (`pages=`), affiliation markers are stripped only from short, unterminated,
  byline-shaped rows, so body citation superscripts there survive.
- A title split across two `doc_title` regions is now joined into one title
  section instead of truncating `detected_title` and stranding a level-1
  section that later headings parent under; a first region that reads as a
  journal masthead is not extended, and a later region that reads as a
  personal-name byline keeps its own section, so the authors stay in the
  byline. Numbered study headings ("2 Study 1",
  "3. Experiment 2") now open scopes like unnumbered ones, so the second
  study's Method/Results no longer fold under the first study's. Reference
  and abstract hint regions reuse the adjacent printed heading when it spells
  the hint's name differently ("Literature Cited", "5 References",
  "Bibliography", "Reference List", "Abstract:", or "Summary" directly above
  a front-page abstract) instead of leaving an empty printed section beside
  a synthetic one; "Author summary", a later "Summary" or "Supplementary
  references" stay separate sections. A "Reference List" heading now
  classifies as References.
- PDF float accounting no longer duplicates caption text that de-duplication
  already consumed, and unowned captions replay where they were printed
  instead of after all body text. Uppercase or unmarked panel titles with a
  description ("(A) Congruent trials", "A Congruent trials") now reach the
  figure caption instead of disappearing from the export. Dotted table
  labels ("Table 3.1") no longer reserve a printed id, continuation pages
  sharing one printed label no longer raise a false id-conflict warning, and
  floats keep document order instead of being resorted by id. Header-only
  tables (a `<th>` header with no rows, or a markdown header plus separator)
  are kept instead of dropped and export their header row in `contents`; a
  one-row region without `<th>` still drops, since that shape is usually a
  publisher label or masthead box. A bare panel marker joins the vertically
  nearest same-page figure group when one is near, and otherwise the next
  labelled figure as before.
- Reference lists are also segmented as one stream of printed lines, with the
  evidence for where each entry starts pooled instead of tried tier by tier. The
  cascade reconciled two readings of the list (layout rows with their line
  breaks flattened, and text-layer lines captured from the first "References"
  heading to the end of the file) through exact text probes under one gate, and
  a declined tier's evidence was thrown away, so a list crossing a page break
  with a running head in it, a list the geometry model labelled well but whose
  lines did not align, or a list of short entries came out merged, cut short or
  dropped. The stream reads the text-layer lines inside the located section's
  layout boxes, page after page (a box without usable text-layer lines, such as
  an OCR'd or scanned page, contributes its text line by line), keeps a line
  the box edge cut short by a letter or two in the row text, reads a box that
  repeats an aggregate box's text once, drops manuscript line numbers and page
  furniture, and stops at a heading that ends the list (Acknowledgements,
  Funding, Appendix, Data availability and the like) when the line before it
  closes an entry. Furniture is a line in a header, footer or page-number box,
  or a line at a page edge that is a running head (its text, digits masked,
  recurs at an edge of two or more pages and has six letters or more, and it
  holds no DOI, URL, arXiv id or ISBN) or a page number (a lone number whose
  offset from the page index recurs on another page). Each line's start is voted
  by the geometry model's per-line probability, author/year, Vancouver, all-caps
  and corporate onsets, "same author" dashes, the first line of a layout box,
  hanging indent, a vertical gap and the previous line ending in a DOI, a URL or
  a DOI link. A line opening on an OCR speck glued to a family name (".lehrer,
  H. R.") is not voted down as a continuation. A printed sequence counting up by
  one ("[n]", "n.", "(n)", roman numerals, a second list numbered from 1 again
  included), bullets or bracketed labels decide instead when the list has them.
  A sequence keeps one marker style, and a line numbered 0, opening on an
  edition, supplement or month word ("3. Aufl.", "10 Suppl") or standing off the
  list's marker column takes no place in it. An entry printed out of order still
  opens, and a numbered list ends with its last entry's box. A second work
  printed on its own line under the same number opens an entry when it starts a
  reference box of its own and both works carry a date or DOI; a manuscript
  history line after the list ("Received April 26, 1972.") never does. A
  fragment that opens in lower case with no date or DOI rejoins the entry before
  it, an entry holding two DOIs is split after the first, and a numbered entry
  is never dropped as a short fragment without a year. A reference list split
  into two sections, a non-English heading ("Referencias") over the first page
  and a synthetic "References" section for the reference boxes on the next, is
  read whole. Parsing is unchanged.
- The cascade still runs, and its result stands unless it fell back (region
  recovery, CRF, marker split) or found nothing, most of its entries came from
  the merged-reference splitter, or it under-yielded against its credible entry
  starts; then the line stream's result is used when its quality is at least the
  cascade's. A selected geometry or LLM-anchor result gives way only to a stream
  whose quality is higher by 0.15. The stream never replaces a result with fewer
  entries than that result has distinct ones (a segment read twice, nearly alike
  and with the same years, counts once), nor on a paper with a rotated reference
  page, where its line geometry is unreliable. Quality is the share of the
  section's full text the entries cover (so text the stream leaves out costs it)
  times the share of entries that look like one complete reference: not a
  fragment, and not a merge (two DOIs, two publication years once access and
  first-publication dates are set aside, two author-date or Vancouver dates, a
  second reference the merged-reference splitter can see, or an outlier length).
  Both segmentations are scored the same way, a numbered entry counting as
  complete in either. `extraction.diagnostics.reference_yield.attempts` records
  the stream as a `line_stream` attempt with the reason for the decision and
  both qualities (`stream_quality_…`, `cascade_quality_…`), and a replaced
  attempt is marked `superseded_by_line_stream`. The stream's spans index its
  own text (flag `stream_text_offsets`); a joined split section is flagged
  `split_section_joined`. Any error in the stream keeps the cascade's result.
- Roman list numbers ("I.", "IV.") are stripped from the NER parser's input in
  a list numbered that way, as arabic ones already were. They were parsed into
  the first author ("V. Lal, S. K. L.").
- The NER reference parser's field boundaries are repaired from the reference
  text before the references are finalized. A web reference whose name was
  tagged as its author, cut short or split in two takes that name as its title
  ("AWS Wavelength. https://…. Accessed …"). A title that ran on is cut at the
  closing quote of a quoted title, a URL or access date, a news dateline
  ("Outlet, 18.11.2011"), a place-and-year imprint, a bracketed English
  translation or GOST material mark, a language note ("(Hindi)"), a statement
  of responsibility ("/ A. A. Yuldashev") or a year followed by notes
  ("… aplicada. 2000. 264f. Tese …"); an author span that ran on through a dash into
  the title is split ("LIPSZYC, Delia — Domínio Público"). A year read off an
  access date gives way to the one publication year the reference prints, and
  a reference with no tagged year takes the one year it prints as a date
  outside its title, URLs and access dates, or else a year from a full numeric
  date ("21-01-1983") that no article-history label ("Received:",
  "Recebido:") introduces. A title ending in "retrieved", "accessed" or
  "available online" with no URL or date after it stays whole, and a year
  inside a title ("… Earthquake of June 16, 1964. Part 2. …") is not taken as
  the reference's year when the reference prints another. Each repair needs
  its own textual signal and fills other fields only when they are empty;
  references parsed by the LLM are unchanged.
- The NER decoder reads a YEAR span that holds a full date by its four-digit
  year: "18.11.2011" was read as 1811 and "3 March 2011" as 3201.
- PDFium joins a line ending in a hyphen, which it reads as U+FFFE, to the next
  printed line. The page lines the reference line stream reads break there
  again; the geometry segmenter's own line capture is unchanged.
- A reference printed as "SURNAME, Given — Title, Place, Publisher Year" gets
  its byline and title from the text when the NER tagger tagged neither (the
  reference was dropped), only the surname, or the given names as the start of
  the title. The dash ends the byline; a title the tagger missed runs to its
  first comma, and one it started on the given names keeps its end.
  Dash-joined co-author lists and titles the tagger started after the dash are
  left as they are.
- A thesis title that opens on a quotation keeps its subtitle: the NER field
  repair no longer cuts "“Somos as pessoas …”. Infância e cenários de
  participação pública: … . 2014. 524 f. Tese …" at the closing quote, since a
  thesis has no container for the title to run into. A thesis note run into
  the title ("…,” Ph.D. dissertation, …") is still cut.
- An editorial note printed as an entry of the reference list ("(This is a
  series of short articles by … .)") is no longer exported as a reference: the
  NER field repair clears an entry that is one parenthesised sentence of four
  or more words with no digit in it.

### Added

- References from footnote and endnote citations. Law, history and much of the
  humanities cite in notes and print no reference list, so bibr exported an
  empty `bib` for them. When no reference list is found, or the one found
  parses to at most two references, and at least five notes cite works in full
  (and at least fifteen times as many notes as the located list has
  references), the notes' citations become the reference list. Each note is
  split into its citations; lead-ins ("See", "Cf.", "Voir", "Véase") and
  commentary before a citation are dropped, repeats ("Ibid.", "Id.",
  "op. cit.", "supra", "ref. 5") are skipped, and the rest goes through the
  configured reference parser. With the NER parser (the default), a citation
  the tagger finds nothing in keeps the quoted title it opens on; the LLM
  parsers have no such fallback. A later short form of a work folds into its
  first citation (never one dated to another year), so each cited work is one
  reference, whose `text_id` is the note that first cites it. With the LLM
  parsers a reference takes the first note whose citation carries its title,
  or the note at its position when the parser returned one reference per
  citation, and its `text_id` is null otherwise. In-text numbers are not linked to such a list: the
  numeric citation tiers are off for it, because a note mark is not a
  reference number (the note marks keep their `foot` xrefs). The export marks
  such a list with the `REF_FOOTNOTE_CITATIONS` warning,
  `extraction.fields.bib.source` `footnotes` and a selected `footnotes`
  attempt in `extraction.diagnostics.reference_yield`. When no list was
  located, `REF_SECTION_NOT_FOUND` stays beside it ("…; the references were
  read from the notes"): the paper may still print a list the locator missed.
  A note longer than 8,000 characters is not read, and a failure reading the
  notes leaves the references as the located list has them. A paper whose
  located list parses to three or more references is never touched. The new
  `REF_FOOTNOTE_CITATIONS` setting (default on) turns it off. The export
  schema's `bib[].text_id` description now names the note row (schema
  regenerated; no field changed).
- New `OCR_NATIVE_TEXT_HEADER_FOOTER` setting (default off): read header and
  footer regions from the PDF text layer instead of OCR on born-digital PDFs,
  under the same printable-ratio gate as body text. Default output is
  unchanged; enable it to compare.
- PP-DocLayoutV4 support, not yet the default. PaddlePaddle keeps
  `PaddlePaddle/PP-DocLayoutV4_safetensors` private until its release, so bibr
  still loads PP-DocLayoutV3; switching is a settings change behind an
  evaluation gate (see the Configuration guide, "Layout model generation").
  `scripts/export_onnx_layout.py` exports either generation, and the bundle
  manifest's `architecture` selects the pre- and post-processing of the ONNX
  runtime; the torch runtime loads V4 through `LAYOUT_MODEL_ID` once
  transformers ships it. V4 keeps V3's 25 region labels. bibr uses the
  rectangle enclosing each predicted quadrilateral and decodes V4's reading
  order (a successor graph made acyclic, sorted topologically, with
  relative-order votes breaking ties) in numpy, without scipy. It matches
  transformers' processor except where scores tie exactly or are NaN, which a
  trained head's output does not produce. A bundle or checkpoint whose label
  list differs from the one bibr maps, or a V4 bundle that declares none, is
  refused. Under the ONNX runtime a `LAYOUT_MODEL_ID` naming a different
  checkpoint than the bundle's source is logged as unused.
- `LAYOUT_MODEL_ID` names the torch layout checkpoint (default
  `PaddlePaddle/PP-DocLayoutV3_safetensors`). The serve image bakes it next to
  `LAYOUT_MODEL_REVISION`.
- Parquet corpus tables. `bibr tables <exports> --out DIR`, `bibr.write_tables()`
  and `bibr batch` (into `<out>/tables/` after every run; `--no-tables` skips
  it) write any number of exports as one Parquet file per table: `paper` (one
  row per paper), every record and match table, and `extraction_*` files for
  the processing lists. Rows start with `paper_id`; column types come from the
  schema, so every file has the same columns whatever papers it holds, with
  lists and nested records kept as Arrow lists and structs. `pyarrow` is now a
  core dependency.
- `CROSSREF_NOT_FOUND_TTL_SECONDS` (default 1 day, `0` disables): the Crossref
  response caches now remember a DOI lookup's 404 (no record, typically a
  malformed DOI or one registered elsewhere) for that long. Repeat lookups then
  skip the rate-limited request, and the DOI is left out of the bulk prefetch. A
  remembered 404 behaves exactly like a live one: the reference gets no Crossref
  match and no bibliographic search. With `CROSSREF_REDIS_CACHE` on it survives
  restarts, so re-running a batch no longer re-spends a request on every known
  missing DOI.
- Captured reference training records carry a `provenance` object with the
  label source, LLM provider and model, prompt name and hash, and bibr version.
- Evaluation artifacts now record a `bibr_dirty` flag (uncommitted tracked
  changes in the scoring checkout) and an `eval_code_sha256` digest over
  `evaluation/*.py`, so a score from a patched worktree no longer stamps
  the same provenance as unpatched code. No metric definition changed.
- `bibr.export.PaperExportReader`, a lenient reader model for any 12.x export,
  generated from the strict `PaperExport` models. `Result.model` is an instance
  of it when built from a dict, and it remains a `PaperExport` subclass.
  `docs/schema/bibr-export-v12-reader.schema.json` is its JSON Schema, published
  alongside the strict `bibr-export-v12.schema.json`.
- GROBID can be scored with the same evaluator as bibr. `python -m
  evaluation.grobid_tei` writes GROBID TEI as 12.0 exports (producer `grobid`,
  the converter in `extraction.converter`), carrying every field the evaluator
  credits: title, DOI, authors with their contacts and affiliations, abstract,
  keywords, and each reference's title, container, authors (given names
  included), editors apart, volume, issue, pages, year and DOI, plus body text
  for the section benchmark. `python -m evaluation.grobid_run` sends a
  directory of PDFs to a GROBID server with fixed parameters (no
  consolidation, raw citations and affiliations included), bounded
  concurrency, timeouts and retries, and writes a manifest of the GROBID
  version, parameters, and every PDF's digest, wall time and outcome. A failed
  paper stays in the manifest's `ids`, so `--expected-ids` keeps it in the
  denominator; `--ids-file` limits the run to the cohort bibr is scored on, so
  both tools share one list. Whatever fails one paper is recorded for that
  paper, in the runner and the converter, and the rest go on. `--resume`
  refuses to continue a run over other paper ids, or when the server's GROBID
  version, the request parameters or a `--grobid-image` given on the resume
  differ from the manifest's.
- `OCR_PADDLE_RAPID_MLX_EXTRA_ARGS` (default empty): extra CLI args for the
  managed Paddle Rapid-MLX OCR server (`paddle-rapid-mlx`), parsed like
  `OCR_PADDLE_MLX_EXTRA_ARGS`. The two Apple-Silicon Paddle runtimes still
  share `OCR_PADDLE_MLX_PORT`, because the `paddle` chain never runs them at
  the same time.
- `bibr.ocr.pdf_links.read_uri_links()` reads a PDF's URI link annotations
  (page, rectangle, target), and `doi_from_uri()` the DOI a doi.org or `doi:`
  link targets, with HTML entities and percent-encoding undone; a target holding
  a NUL or a replacement character, or not DOI-shaped once decoded, yields none.
  The PDF inspection now captures every page's text-layer lines and its URI
  links in the layout frame, numbered by PDF page. A reference whose text prints
  no DOI takes the one targeted by the only DOI link over its own lines, as
  MDPI, BMJ and IOP print it only behind a "[CrossRef]" label; the reference
  yield receipt records `doi_from_link_annotation`. This applies with the NER
  parser, the default.

### Changed

- `bibr chew --dry-run` now reports a Blockers section and exits 1 when the
  real run would fail immediately: missing inputs, missing LLM credentials
  (key lookup only, no client is built), an unstartable managed local LLM
  backend, and the PDF OCR/image runtime. `bibr batch --dry-run` runs the
  same local preflight (the PDF OCR/image runtime) the real run does and
  exits 1 with it. A clean preview still exits 0.
- Removed the shipped `bibr.metrics` package: the `PerformanceRecorder`
  (whose only consumer was never published, and whose per-request peaks were
  process-lifetime maxima) has no in-repo callers left, so `bibr.metrics`
  no longer imports.
- `bibr serve` no longer runs two rotating writers against one
  `METER_LOG_PATH`. The API process writes request records to `METER_LOG_PATH`
  itself while the worker writes extraction records — the only ones carrying
  `llm_usage_totals` — to the sibling `<stem>.worker<suffix>` file, each
  process rotating only its own file, so records are neither lost nor
  duplicated across rotation. Operators tallying token usage must read both
  files: `METER_LOG_PATH` alone holds no extraction records.
- The OCR cache format is version 11: a bundle also holds the page text lines
  and URI links the reference line stream reads. Older bundles are re-run
  rather than read without them.
- The OCR cache format is version 12. A bundle stores its regions after the
  native-text fill, and the cache key cannot see code changes, so a version 11
  bundle would serve native text with the old word spacing and page box (see
  Fixed); such bundles are re-run.
- The identity stage is the only step that sets `metadata.doi`. The
  core-metadata extractor no longer looks for a DOI, and the no-LLM
  document-information fallback no longer fills one from a PDF's Subject or
  Keywords: a DOI the paper does not print is never exported. A PDF's
  document-information DOIs and its DOI link targets are recorded as
  `agreement_only` rows in `extraction.identity.receipt` (`source_kind`
  `pdf_info`, `link_annotation`); they take no part in the selection.
  `extraction.fields.doi.source` names the selected candidate's `source_kind`
  (`sentence`, `header`, `footer`, `publication_region`, `text_layer`, or
  `native` for a JATS or HTML article-id) instead of `identity`. The export
  schema changes only by describing the new receipt values.
- Enrichment looks up the paper's own DOI alongside the reference lookups
  instead of before them, so a DOI-bearing paper's references no longer wait
  one Crossref round-trip. If the self-DOI lookup fails, the reference lookups
  still finish before the enrichment is reported partial.
- On CPU-only machines the layout detector runs one page at a time unless
  `LAYOUT_BATCH_SIZE` is set explicitly. Batching pages on CPU only grows
  memory use without running faster.
- CPU sessions for the layout detector and the sentence segmenter no longer
  use the ONNX Runtime CPU arena, which otherwise holds its peak allocation
  for the life of the session. The smaller footprint costs about 10% more
  wall time on CPU.
- In aggressive memory mode the NER reference parser loads on CPU rather than
  the GPU and is released after post-parse. Balanced and keep-all modes keep
  the previous device choice (CUDA when available) and keep it loaded across
  files in one process; set `NER_DEVICE` to override.
- The equation fallback sends fewer methods/results sentences to the LLM:
  sentences whose digit-bearing parentheticals are only author-year citations,
  bare years, or figure, table, supplement, equation or section references are
  skipped — unless the surrounding prose carries digits of its own, in which
  case they are still sent, as is any sentence with statistic-like content.
  Measured over three public JATS corpora (3927 papers), about 18% of
  sentences with digit-bearing parentheticals are skipped, all
  citation/reference-only; no equation in the stored exports came from a
  skipped sentence.
- Choice-like settings are validated at load: `LLM_PROVIDER`, `LLM_BACKEND`,
  `LLM_INSTRUCTOR_MODE`, `LLM_STRUCTURED_BACKEND` and `RAPID_MLX_SPEC_DECODE`
  only accept their documented choices. Values match case-insensitively (so
  `OLLAMA` still works and now normalizes to `ollama` instead of skipping
  the auto-tune), and the description's own `json_object` spelling of
  `LLM_INSTRUCTOR_MODE` now means `json`. `OCR_BACKEND` stays free-form on
  purpose: private OCR aliases with an explicit `OCR_PROFILE` still load.
  Migration: a typo that used to load and misbehave now fails at startup
  with an error listing the allowed values.
- Semaphore/RPM settings reject `0`: `LLM_RATE_LIMIT_RPM`,
  `OCR_VISION_RATE_LIMIT_RPM`, `CROSSREF_RATE_LIMIT_RPM`,
  `OCR_MAX_CONCURRENT_FILES`, `OCR_MAX_CONCURRENT_REGIONS`,
  `OCR_CONCURRENT_REGIONS_PER_FILE`, `CROSSREF_ENRICH_CONCURRENCY`,
  `BIBR_RESOLVER_LIMIT` and `PIPELINE_MAX_CONCURRENT_POST_PARSE`, plus
  `CROSSREF_REQUEST_TIMEOUT`, `ROR_REQUEST_TIMEOUT` and
  `BIBR_RESOLVER_TIMEOUT`. (`BIBR_RESOLVER_SEARCH_CONCURRENCY` already had
  its bound.) A zero RPM used to raise `ZeroDivisionError` on the first LLM
  call and a zero concurrency deadlocked the counting semaphore, so `0`
  never worked — set an explicit positive value instead. Probability-like
  knobs (`LLM_LOCAL_MEM_FRACTION`, `OCR_MIN_SUCCESS_RATE`, the
  `ML_*_MIN_CONFIDENCE` thresholds, `REF_GEOM_SEG_CASCADE_THRESHOLD`,
  `REF_GEOM_MIN_ALIGN_YIELD`, `REF_SEG_MIN_SOURCE_RECALL`) reject values
  outside `0`–`1`.
- The literal `null` now sets `None` on nullable fields, so a section field
  can be set to its documented null from the environment (top-level fields
  already accepted it). Blank values keep the meaning they had: a blank
  nullable string disables (`LLM_REASONING_EFFORT=`, `ML_*_MODEL_ID=`), a
  blank per-call override (`LLM_REASONING_EFFORT_AUTHORS=`,
  `LLM_REASONING_EFFORT_CITATIONS=`) omits the parameter for that call while
  the global effort still applies elsewhere, `BIBR_RESOLVER_SOURCES=` still
  means the resolver's own tier, and other blank lists stay empty. A blank
  for a plain `str` field stays blank, as before, unless its default is
  computed; a blank for any other field now loads as the default — or `None`
  where the field is nullable — instead of failing. Two blanks change
  meaning: `RAPID_MLX_SPEC_DECODE=` used to load as blank and disable
  speculative decoding with a warning, and now means `auto`; `CACHE_VERSION=`
  used to pin the serve result cache to an empty version, and now means the
  computed code hash, so a deploy invalidates cached results again.
- Evaluator metric definitions changed, and `evaluation/evaluate.py` now
  records `metrics_version: 5`. Scores with `metrics_version` 4 and 5 do not
  compare; re-score saved predictions before comparing them. The
  `run_info.json` that `bibr batch` writes into `--out` is no longer read as a
  prediction: it added an unmatched paper with an empty id, was listed in
  `prediction_ids`, and changed `predictions_tree_sha256` on every run. The
  micro-averaged reference accuracies (`micro_mean` on the `ref_*_acc`
  metrics) count a paper whose gold carries the field but whose matched pairs
  do not, for example one whose bibliography was lost, as misses over its gold
  references; they left it out, so a paper that lost every reference could
  leave `micro_mean` at 1.0. Section-text tokens keep letters in every script:
  only ASCII letters and digits survived, so a Cyrillic or Chinese section was
  scored on its numbers and "Straße" split in two. Han, kana and Thai text
  gives one token per character. Section-text results record
  `metrics_version` too.
- `paddle-rapid-mlx` no longer reads `OCR_PADDLE_MLX_EXTRA_ARGS`, which is now
  for `paddle-mlx-vlm` only. The two runtimes have different command lines,
  so a flag only one of them accepts made the other exit at startup and the
  `paddle` chain fall through to the next candidate. Migration: move a value
  tuned for Rapid-MLX to `OCR_PADDLE_RAPID_MLX_EXTRA_ARGS`.
- An OCR server URL now selects the same backend everywhere.
  `LocalPipeline(ocr_url=...)`, `bibr.chew`/`Chewer` and `bibr mcp --ocr-url`
  follow `bibr chew --ocr-url`: a bare URL, the `paddle` selector and any
  Paddle backend connect to a Paddle server (`paddle-http`), and a GLM
  backend (`glm`, `glm-*`) connects to a GLM server (`glm-http`). Given a
  URL, the library used to start `glm-http` for every request except
  `paddle-http` and `serve-http`: a bare `ocr_url`, the `paddle` selector,
  every local Paddle runtime (`paddle-vllm`, `paddle-rapid-mlx`,
  `paddle-mlx-vlm`) and the cloud vision backends. A Paddle server therefore
  got GLM prompts and its tables came back as undecoded OTSL markup.
  Without an explicit backend (`--ocr`, `ocr=`, `ocr_backend=`), the
  configured `OCR_BACKEND` is the request, so `OCR_BACKEND=glm-http` keeps
  GLM at every entry point; `bibr chew --ocr-url` used to ignore it. A
  cloud vision `OCR_BACKEND` (`gemini`, `openai` or `anthropic`; the cloud
  tier of `bibr setup` writes `gemini`) never replaces a URL the caller
  passes: the run uses that server as `paddle-http` and sends no page image
  to the cloud provider. An explicit cloud vision backend plus a URL keeps
  calling its provider, logs that the URL is ignored (`OCR_VISION_BASE_URL` moves its
  endpoint) and drops the URL, so it no longer splits the OCR cache; the
  library used to start `glm-http` for it and the CLI `paddle-http`. A
  `ResourceManager` built directly with a URL now starts the backend its
  OCR cache identity names; it could record `gemini` or a local runtime and
  start `glm-http`. Migration: library users who pass a bare `ocr_url` for
  a GLM server must now pass `ocr_backend="glm"` (or `"glm-http"`;
  `ocr="glm"` in `bibr.chew`).

### Security

- **A `bibr serve` without `AUTH_API_KEY` no longer takes orders from web pages.**
  Loopback was its only boundary, and a page open in the operator's browser could
  cross it: a cross-site form POST needs no CORS preflight, and a DNS-rebinding page
  reaches 127.0.0.1 under its own host name and reads the answers, `/mcp` included,
  whose rebinding protection was switched off. Without a key the server now answers
  only a `Host` of `127.0.0.1`, `localhost` or `[::1]` (`421` otherwise), refuses
  state-changing requests from another site's `Origin` or with
  `Sec-Fetch-Site: cross-site` (`403`; origins listed by name in `CORS_ORIGINS` are
  accepted, `*` admits none), and turns the MCP transport's rebinding check on with
  the same names. A keyless bind is accordingly limited to `127.0.0.1`, `::1` and
  `localhost`; another loopback address such as `127.0.0.2` needs a key. `bibr batch
  --serve-url`, MCP clients, curl and the operator's own browser on `/docs` are
  unaffected. With a key nothing changes; a proxy or tunnel in front of the server
  needs one.
- **Upstream errors no longer put the OCR or Crossref URL into exports and error
  bodies.** An httpx status error quotes the full request URL, user-info and query
  included, and region, page and file OCR failures and Crossref enrichment failures
  copied it into `extraction.warnings`, the `422` body and the job error. They now
  name the error and its status (`HTTPStatusError: HTTP 400 Bad Request`), other
  messages have URLs replaced by `<url>`, and the serve error body drops URLs too;
  the full text stays in the (scrubbed) log.
- **The log scrubber covers exceptions passed as arguments.** It rewrote only the
  `str` arguments of a record, so `logger.warning("...: %s", exc)` — the common
  form — logged `?key=…`, bearer tokens and URL passwords from the exception
  unmasked. It now masks every argument, keeping the argument tuple that formatters
  such as uvicorn's access-log formatter unpack, or freezes the masked message when
  that cannot be done argument by argument; and it masks a password-only URL
  (`redis://:password@redis:6379/0`) as well.
- **`bibr setup` writes a new `.env` readable by its owner only (0600)**, as
  `bibr config set` already did; it was created with the umask's mode (usually
  0644), readable by every account on a shared machine. An existing file is
  rewritten in place as before, keeping its mode, owner and links.
- **Bearer keys are not sent over plain HTTP to public hosts.** `bibr batch
  --serve-url` and an `LLM_BASE_URL` or `OCR_VISION_BASE_URL` receiving an API key
  had no scheme check. `http://` stays allowed for loopback and private-network
  hosts (LAN or tailnet addresses, single-label names,
  `.local`/`.internal`/`.lan`/`.ts.net`); a public host needs `https://`, or
  `--allow-insecure-http` for `bibr batch` and `LLM_ALLOW_INSECURE_HTTP=true` for the
  LLM key, which the vision endpoint also receives. The pipeline, `bibr setup` (model
  listing and connection test) and `bibr doctor` apply the same rule; the wizard asks
  again, or records the opt-in, instead of sending the key. `bibr batch` also warns
  when its token goes over plain `http://` to a LAN host, and its examples now use
  `https://`.
- **Script-capable links are dropped from exports.** `javascript:`, `vbscript:` and
  `data:` targets from HTML, JATS or DOCX links reached `url[].href`, `bib[].url`
  and the match rows' `url` and `license_url` (taken from the Crossref record as
  deposited), which readers render as anchors. Other schemes pass; none of the
  evaluation corpora carries a script-capable link.
- **`chew_url` in `bibr mcp` keeps a downloaded file inside its temporary
  directory on Windows.** A server-chosen name such as `D:evil.pdf` discarded the
  directory and wrote to drive D. The name is now reduced to one plain component:
  characters Windows forbids are replaced and device names such as `NUL` prefixed.
- **The serve response cache and the OCR cache are keyed on the full SHA-256.**
  The shared response cache used a 64-bit prefix, so two crafted files could share
  one cached result. It also ignored the file extension, which picks the parser:
  the same bytes uploaded as `.html` and then `.xml` got the HTML result back for
  the cache's lifetime. Both keys changed, so existing response and OCR cache
  entries are no longer read: the first request for each file extracts again, and
  old OCR cache files can be deleted.
- **Model bundles load through an allowlist.** The restricted joblib loader refused
  a list of dangerous modules, which any allowed module could hand back as an
  attribute, and it did not cover object-array payloads or joblib's pre-0.10
  format. It now resolves only the numpy, scikit-learn and joblib classes the
  front-role and geometry-segmenter bundles are built from, reads object arrays
  under the same allowlist, and refuses the old format. The shipped bundles load
  to identical models.
- **`REDIS_PASSWORD` no longer shows inside `REDIS_URL`.** `repr()`/`model_dump()`
  of the settings and `bibr config show` (and the batch ledger's settings snapshot)
  printed it in the URL they mask elsewhere; URL passwords are masked now.
- **`REDIS_PASSWORD` reaches the other Redis URLs on the same server.** It was
  added only to `REDIS_URL`, so a host-only `JOBS_REDIS_URL` or
  `CROSSREF_CACHE_REDIS_URL` on the compose Redis connected unauthenticated, and a
  user-only URL (`redis://default@redis:6379/0`) stayed without a password. A
  unix-socket URL gets it as before (`unix://:password@/path/redis.sock`), and so
  does a sibling URL on the same socket. A URL on a different server, or with its
  own password, is left alone.
- `ML_CLASSIFIERS_REQUIRED=true` is now enforced on the local pipeline, not
  just in serve. A required classifier that fails to load fails the file
  with code `classifier_required_failed` and a message naming the setting.
  The run used to continue silently without the classifiers; set
  `ML_CLASSIFIERS_REQUIRED=false` to allow the run to continue without them.
- `save_paper` writes only `.json` files and refuses to overwrite an
  existing file unless `overwrite=True` is passed explicitly.

### Removed

- Dead helpers with no callers anywhere (including tests):
  `snapshot_download_no_symlink`, `onnxruntime_available`,
  `ONNX_TOKENIZER`, `vllm_mlx_available`, `TAG_TO_IDX`, and
  `bibr.batch.runner._print`.

## [0.5.1] - 2026-09-12

### Fixed

- Cancelled OCR and local LLM startup reclaim servers that finish starting after
  cancellation. Shutdown waits for startup and completes resource cleanup even
  when interrupted repeatedly.
- Cancelled local sentence segmentation retains its inference lock until the
  worker finishes, preventing concurrent inference or premature model unloading.
- OCR cache hits preserve page-failure counts and warnings, and recheck the
  current minimum success ratio. Older entries without this evidence are rebuilt.
- Served requests can enable reference parsing and Crossref enrichment when the
  deployment defaults reference parsing to off.
- Layout initialization failures affect only PDFs in mixed batches; native
  documents continue through the pipeline, including streaming runs.
- Closing a pipeline releases resident layout and segmentation models and its
  cached front-matter classifier reference.

## [0.5.0] - 2026-09-11

### Fixed

- Release validation installs macOS's `libmagic` prerequisite and exercises
  Windows with platform-independent fixtures. Windows accepts sealed segmenter
  bundles, tolerates unavailable Unix memory metrics, and preserves upload
  identity and binary bytes. CLI output remains usable with legacy encodings,
  and disabling circuit-breaker deduplication counts failures even within one
  clock tick.
- Use patched vLLM 0.27.0 for the optional CUDA runtime and isolated LLM/OCR
  bootstraps, addressing GHSA-7m6h-x95x-82q5.
- Restore publication-date precision from an unambiguous printed publication
  date, and repair an empty author surname when the printed name and email
  establish a unique partition. Preserve ambiguous and already complete values.
- Preserve selected front-matter author evidence and distinguish explicit absent
  abstracts from inferred opening prose. Author-information tables supplement
  eligible single-record pages; generic literature-summary tables do not.
- Prefer a printed English abstract when parallel versions are available; otherwise
  retain the first complete printed version, without translating or concatenating.
- Stop requesting downstream author roles from metadata LLMs. Custom
  OpenAI-compatible endpoints can recover explicit decoder aborts through one
  validated JSON route, with token caps and chat-template options preserved.
- Structured-response caches distinguish generation schemas and chat-template
  options, and preserve explicit-null versus blank abstract intent.
- Recover a printed article DOI from complete retained OCR of a publisher box above
  its uniquely selected title. Explicit DOI, ISSN and publication labels establish
  identity; cited, ambiguous and truncated evidence remains excluded.

- LLM responses that echo a JSON Schema, including extracted values incorrectly
  nested under `properties`, now fail validation instead of being accepted as
  empty metadata with the schema name as the paper title.

- Numeric citations now follow reliable printed reference labels after dropped or spurious
  bibliography entries shift internal IDs. Citation diagnostics use the same corrected
  targets; duplicate and missing labels in that mapping cannot select a different entry.
- Reference-type inference reads the complete printed reference, recognizing thesis,
  preprint, conference and report labels outside the title when the parser omitted a type.
- GROBID benchmark runs accept both plain-text and JSON version responses without putting
  a JSON object into snapshot filenames or version columns.
- Dependabot CI keeps the coverage threshold and stores its report without attempting
  a Codecov upload that requires an unavailable Actions secret.

- **Release tests collect on Windows again.** The process-group signal guard
  only installs where `os.killpg` exists; Unix runtime tests supply their own
  mock on other platforms.
- **Cancelled REST and MCP extractions retain their admission slots.** The
  in-flight slot now belongs to the dispatch task until it finishes, so cancelling
  a caller cannot admit more work while its extraction is still running. Oversized
  MCP uploads are also rejected before allocating a decoded base64 copy.

- Async-job shutdown stops workers even if a dependency consumes cancellation while
  completing a request. Queued uploads are discarded instead of starting more work or
  waiting indefinitely for another job.
- **Protected docs smoke tests identify their HTTP client.** Both probes send
  `User-Agent: bibr-ci-smoke/1.0`, avoiding Cloudflare's error 1010 for Python's
  default agent. A browser-signature block is reported separately from an Access
  service-token rejection; anonymous protection and exact-revision checks remain enforced.
- **Docs deployments retain their revision marker.** The CI artifact now includes
  `.well-known/bibr-build`, so protected preview and production checks can verify
  the deployed commit after downloading the built site. Both jobs install Node/npm
  explicitly so Wrangler also runs on a freshly provisioned self-hosted runner.
- Redis-backed job workers preserve shutdown cancellation when a Redis reply arrives
  in the same event-loop turn. This prevents an intermittent Python 3.11 server shutdown
  hang while retaining the configured Redis operation timeout.
- Removed unsupported accuracy tables from the evaluation guide.
- The private-site CI smoke now distinguishes a rejected Cloudflare Access service token
  from a missing build marker, so deployment failures identify the required fix.

- **Exported URLs no longer carry PDF line-wrap artifacts.** A URL broken across a line in the
  source picked up the wrap whitespace when the text was re-joined, and a sentence-final period
  was absorbed into the href. `url[].href` and `bib[].url` are now collapsed and stripped of
  trailing dots at export, idempotently, so a downstream consumer can delete its own patch.
- **A JATS bibliography in `<body>` is no longer dropped.** EuropePMC's `fullTextXML`
  emits the reference list as a body `<sec sec-type="ref-list">` rather than inside
  `<back>`; the parser only looked in `<back>`, so every reference in such a document
  disappeared with no warning and the export shipped an empty `bib` — which is the whole
  contract for a reference-checking consumer. A body-located `<ref-list>` is now ingested
  into the section its producer already wrapped it in. A `<back>` ref-list still wins, so
  no document that parses correctly today changes.
- **JATS consortium authors survive.** A `<contrib>` carrying `<collab>` (a
  working-group or consortium byline) has no `<name>`, so it was emitted as an author row
  with an empty given *and* family name — a `VAL_AUTHOR_BLANK` validation error in place
  of the group's name. The collaboration name is now kept the way Crossref models a group
  author, and a `<contrib>` with no name of any kind is skipped instead of emitting a
  blank row.
- **JATS markup that means a line break no longer fuses words.** Flattening concatenated
  descendant text with nothing between the pieces, so `Cognitive load<break/>and recall`
  became `Cognitive loadand recall`, a structured `<aff>` became
  `Department of PsychologyUtrecht University`, and a two-paragraph abstract ran its
  sentences together. Block-level and structured-field elements now contribute a
  separator; inline markup still does not, so `H<sub>2</sub>O` stays `H2O`. XML comments
  are no longer flattened into the text either.
- **DOCX line breaks and tabs no longer fuse words together.** `<w:br/>`, `<w:tab/>` and
  `<w:cr/>` carry no text of their own and were dropped outright, so a title page laid out
  with Shift+Enter came out as `Cognitive load and recallJane SmithDepartment of
  Psychologyjane.smith@example.edu` — one unsplittable token where the title, author and
  affiliation should be. The same applied to footnote and endnote text, which is where a
  humanities bibliography lives. Those three elements now contribute a separator; adjacent
  `<w:t>` runs still concatenate untouched, because Word splits runs mid-word for
  formatting. Every DOCX fixture in the suite was built from python-docx plain strings,
  which never emit either element, so nothing caught this.
- **An unreadable DOCX is classified instead of crashing validation.** Validation only
  caught `BadZipFile`, but reading a *member* fails differently: `zipfile` raises
  `RuntimeError` for a password-protected entry and a truncated or damaged deflate stream
  surfaces as `zlib.error` from the real-size check. Both escaped
  `_check_docx_corruption` and took down the whole validation call rather than marking the
  file corrupt. A zip whose members are encrypted — what third-party tools produce, as
  opposed to the OLE container Word writes — is now reported as `encrypted_file` rather
  than as generic corruption.
- **The LLM rate limiter no longer freezes `bibr serve` while it probes Redis.** Deciding
  between the shared and the local limiter ran a *synchronous* `redis.Redis.ping()` from
  inside a coroutine. One LitServe worker with `enable_async=True` serves every concurrent
  request on a single event loop, so a Redis that accepts the connection but never answers
  stalled every in-flight paper, not just the caller — 5.1 s of total freeze, measured
  against a wedged-but-reachable Redis. The probe is async now, guarded by a
  loop-bound init lock so concurrent first callers build exactly one limiter, and the
  command round-trip is bounded (`socket_connect_timeout` only ever covered the connect).
  `CrossrefClient` was fixed this way already; `LLMClient` was missed.
- **A reference the LLM returns empty is re-parsed instead of deleted.** A batch item that
  came back with neither a title nor authors was counted as *covered*, so the NER recovery
  never ran for that slot — and then the completeness filter dropped it. One printed
  reference disappeared and every later `bib_id` shifted up by one, so an inline `[8]`
  resolved to what the paper printed as `[7]`, all the way down the list. Nothing warned:
  14 references returned for 15 entries clears the under-yield thresholds. Such a slot now
  counts as missing, goes through the same NER recovery as an entry the LLM skipped
  outright, and is reported if it cannot be recovered.
- **A repeated reference index no longer leaves segment-anchored backfills on.** When the
  LLM's reported indices are rejected the refs are re-numbered positionally, and the
  backfills that copy a printed DOI or issue number off the anchored segment are supposed
  to switch off whenever that mapping cannot be trusted. The check for that looked only at
  the *count*, so three rows labelled 1, 2, 2 for three entries passed it — while entry 3
  was missing and everything after the repeat sat one row off. The result was a
  neighbouring reference's DOI stamped onto the wrong row, which then enriched cleanly
  against Crossref and scored as a confident match. A repeated index now marks the batch
  untrusted too. A batch merely numbered from 1 instead of from `start_index` still stays
  trusted — positional re-indexing fixes that exactly.
- **The OCR disk cache now keys on the model pins.** A complete entry lets the pipeline
  skip layout detection and OCR inference outright, but the key recorded none of the
  settings that select those weights — `LAYOUT_MODEL_REVISION`, `OCR_PADDLE_REVISION` and
  `OCR_PADDLE_MODEL`. Re-pinning a model and re-running over cached papers silently
  replayed the *old* model's regions, so an A/B evaluation of the two pins reported no
  difference because it never ran the new one. `identity.model` did not cover this: for
  every served backend it is the alias (`paddle-ocr-vl-1.6`) that vLLM is launched with
  under `--served-model-name`, while `--revision` takes the pin — the alias is unchanged
  by a re-pin. The cache format version is bumped, so entries written without the pins are
  invalidated rather than trusted.
- **JATS keeps its Greek letters and accents.** The parser reads uploads with entity
  expansion disabled (the XXE and billion-laughs defense), which leaves every *named*
  character entity — `&alpha;`, `&uuml;`, `&deg;`, `&mdash;` — as an unresolved node whose
  text is the literal source string. Titles, author surnames and reference strings shipped
  markup like `M&uuml;ller` and `Effects of &alpha;-synuclein`. Because XML's five
  predefined entities and all numeric references resolve regardless, the output looked
  plausible rather than obviously broken. Named entities are now resolved after the parse
  against the HTML5 character table, which covers the ISO sets JATS DTDs pull in. Entities
  a document declares in its own internal DTD subset are still never expanded — the same
  applies to the ePub package document.
- **Non-ASCII ePub text is no longer mojibake.** The spine is re-emitted as one synthesized
  HTML document for the HTML parser, and that document declared no charset — so html5lib
  fell back to windows-1252 and decoded the UTF-8 bytes wrongly. Every non-ASCII character
  in an ePub's title, authors, publisher and body text was corrupted (`München` →
  `MÃ¼nchen`), affecting every non-English ePub.
- **Numbered bibliographies survive the in-text-citation filter.** Vancouver and IEEE entries
  terminate at the year exactly as a bare in-text cite does, so `"12. Rothman KJ. Modern
  epidemiology. Boston: Little, Brown; 1986."` was dropped as a citation — and because
  survivors are renumbered, one dropped entry shifted every later `bib_id` and repointed
  every numbered citation past the gap. Silent, with one `logger.info` line.
- **Multi-study `Method`/`Results` headings are no longer demoted as running headers.**
  Repetition alone was the test; page furniture's margin-band geometry is now required too,
  so a paper with per-study sections keeps them instead of exporting neither.
- **DOCX, JATS, HTML and ePub inputs no longer crash in the positional abstract fallback.**
  `min()` over page numbers that are all `None` raised `TypeError` for every native-format
  paper that reached it.
- **A crafted ePub can no longer exhaust server memory.** Every zip limit was per member, so
  a spine naming one member N times multiplied all of them: a 1 MB upload reached multi-GB
  RSS and OOM-killed the serve worker. Spine documents, total expanded bytes and repeats are
  bounded now, and percent-encoded hrefs resolve.
- **Statistics keep their sample size.** `(N = 1,204)` truncated to `N = 1` on the thousands
  separator, and a chi-square's own `df` parenthesis emitted a fabricated `N` that then
  vetoed the real match.
- **Figure and table numbers survive float merging.** Mergers renumbered survivors from 1, so
  a body mention of `Figure N` resolved to the wrong figure; renumbering now honours the
  printed label where a caption carries one.
- **Rotated pages map their text correctly.** `page.render()` applies `/Rotate` and the text
  layer does not, so on a rotated page every layout box sampled the wrong region of the PDF.
  Crop-relative coordinates are also emitted in the frame their page dimensions describe.
- **Plus 25 further defects** — a caption-dedup `KeyError` that surfaced as `parse_failed`
  and dropped the paper, an equation-extraction timeout that discarded the regex results it
  had already computed, OTSL row/column spans destroyed by a trailing newline, math exponents
  linked as citations and deleted from the sentence, an OCR backend that could never start,
  an OCR engine orphaned when an earlier stage failed, and a repeat scan whose cost grew
  superlinearly with region length (~11 s on a 50,000-character region, now under 15 ms).
- **`bibr serve` no longer crashes at startup when the `mcp` extra is installed.** LitServe
  0.2.17 enables its own MCP connector whenever the official `mcp` package is importable
  but builds it from the third-party `fastmcp` package, so `server.run()` died with
  `NameError: name 'MCPServer' is not defined` on any install of `bibr[mcp]` (including the
  serve image above). bibr now switches LitServe's detection off — it mounts its own
  `/mcp` endpoint and never wanted LitServe's.
- **The scorer no longer charges an elided page range against its expansion.** Gold keeps
  the printed ending ("486–92"); bibr and GROBID expand it to "492", and the exact
  string compare counted every such pair as a pages miss on both sides. `ref_pages_acc`
  now expands a compact ending against the first page on both sides before comparing.

- **Half-emitted page ranges are completed from the printed reference.** The CRF parser
  drops the start of a range and the LLM parser the end of a compact one ("339-42"); the
  shared finalize step now fills the missing end anchored on the value the parser did
  emit, only when the segment prints exactly one such range, and splits a range lumped
  into one field. Nothing populated is overwritten. This is the LLM-path repair the July
  analysis projected to lift `ref_pages_acc` from 0.389 to 0.745; measured by unit tests
  so far.
- **A plain Linux `bibr chew` no longer bootstraps vLLM behind your back.** The automatic
  `paddle` OCR chain only lists `paddle-vllm` on an NVIDIA GPU with at least 8 GB of VRAM;
  CPU-only and small-GPU Linux machines go straight to llama.cpp (`glm-llama`), as the
  tester guide always said. The managed vLLM launcher refuses to start without a suitable
  GPU (naming the alternatives), and when vLLM is not installed it now *warns* — with the
  `uv sync --extra vllm` remedy — before falling back to the isolated
  `uv tool run --from vllm==0.26.0` environment, which downloads several GB on first use.
  On Python 3.14, where `vllm==0.26.0` has no wheels, the bootstrap pins a managed 3.13
  interpreter instead of failing to resolve. `bibr chew` also checks before loading any
  model that at least one local OCR runtime can start for the PDFs it was given, and
  fails fast with the install hints otherwise.
- **`bibr setup` installs the runtime its Linux plan needs.** The "fully local" plan on
  Linux/CUDA selects the `vllm` extra; it used to select `local`, whose only member is
  Apple-Silicon-only, so nothing was installed and the first chew paid for the bootstrap
  above. The advanced picker no longer offers `local-cuda`, an extra that does not exist
  and made `uv sync` fail before `.env` was written.
- **`glm-mlx` is no longer offered anywhere.** The backend has been disabled since July
  (vllm-mlx produced corrupted OCR text and leaked memory), but the wizard, the `--ocr`
  choices, `bibr doctor` and the quickstart still presented it. `bibr doctor` now reports
  a config that still names it as a failed check pointing at `glm-rapid-mlx`.
- **`OCR_BASE_URL` may end in `/v1`.** bibr appends `/v1/models` and
  `/v1/chat/completions` itself, so the deployment guide's own example
  (`https://ocr.example.internal/v1`) was requested as `/v1/v1/...` and never became
  ready. A trailing `/v1` is now stripped with a warning in `bibr serve`, `bibr chew
  --ocr-url` and the readiness probe. `bibr serve` also honours
  `OCR_BACKEND=paddle-http` for its defaults (served alias `paddle-ocr-vl-1.6`, profile
  `paddle`) instead of silently assuming the GLM `glm-ocr` alias; the guide is corrected.
- **A stalled Redis can no longer wedge `bibr serve`.** The response cache, the Crossref
  response cache and the Redis rate limiter now carry connect, socket and health-check
  timeouts, and every cache touch on the request path (read, single-flight lease, release,
  write) is additionally bounded by the new `CACHE_OPERATION_TIMEOUT_SECONDS` (default
  5). A Redis that accepts connections but never answers now degrades to a cache miss
  instead of holding every request — and its admission slot — forever.
- **A bearer token containing non-ASCII bytes is rejected with 401, not 500.** The
  auth middleware and `/ready` compared the header as text, and `hmac.compare_digest`
  raises on non-ASCII strings; the comparison now runs on UTF-8 bytes.
- **502 bodies no longer name the internal OCR endpoint or the models it serves.** The
  readiness errors raised by `bibr serve`'s OCR backend (unreachable, not ready,
  cooling down) included `OCR_BASE_URL` and the server's model list; those details now
  go to the operator log only, and the client sees the expected served alias at most.
- **Idle MCP sessions now expire.** The serve MCP endpoint closes a client session after
  `MCP_SESSION_IDLE_TIMEOUT_SECONDS` (default 1800) of inactivity and drops its papers,
  as the MCP guide already promised. A client that reconnected without `DELETE` used to
  pin its session — and up to sixteen full exports — for the process lifetime.
- **Docker Compose publishes the API on loopback and passes the Redis password safely.**
  `bibr-serve` was published as `0.0.0.0:8000`, which Docker routes past host firewalls,
  with plaintext bearer tokens on the wire; it is now `127.0.0.1:8000` unless
  `BIBR_PUBLISH_HOST` says otherwise. `REDIS_PASSWORD` is no longer interpolated raw into
  `REDIS_URL` — a password with URL metacharacters silently disabled the cache — but
  handed to bibr, which URL-encodes it into the connection URL itself.
- **`LLM_LOCAL_MODEL` no longer defaults to the MLX weights on every platform.** The
  config default was `numind/NuExtract3-mlx-8bits`, and the CUDA vLLM and llama.cpp
  launchers read it too, so a hand-written `.env` with `LLM_BACKEND=vllm` or `llama-cpp`
  downloaded 4.8 GB of MLX weights and failed to load. Unset now resolves per backend
  (bf16 for vLLM, GGUF Q4_K_M for llama.cpp, 8-bit MLX on Apple Silicon); `bibr setup`
  keeps writing an explicit value.
- **`bibr setup` and `--llm local` no longer pick vLLM for a GPU that cannot hold the
  model.** The rule was "vLLM above 8 GB", but NuExtract 3's only vLLM variant (bf16)
  needs 11 GB, and the fit filter was dropped silently when nothing fit — a 9-10 GB
  card got a plan that OOMed after OCR. Both now choose vLLM only when a vLLM variant of
  the recommended model fits and llama.cpp otherwise; the wizard says which half (OCR,
  LLM, or both) needs `llama-server`.
- **The managed local LLM bootstrap matches the OCR one.** When vLLM is not installed the
  LLM launcher now warns (naming `uv sync --extra vllm`) before its `uv tool run`
  bootstrap and pins a managed Python 3.13 on 3.14, where `vllm==0.25.1` has no wheels
  and the `vllm` extra installs nothing; it used to fail there after OCR with "LLM
  server start failed" while `bibr doctor` reported vLLM as available. `bibr doctor`
  now says the runner is uv-managed, that the first run downloads several GB, and
  what 3.14 implies. Python 3.14 is listed in the package classifiers, matching CI.
- **`bibr.chew()` and `bibr.Chewer()` check the LLM before loading any model.** The
  library ran layout and OCR before discovering a missing API key or an unlaunchable
  local backend; the CLI already checked first. Both entry points now run the same
  preflight (skipped with `no_llm=True`), raising the provider's `ValueError` for
  credentials and `ConfigurationError` for a managed local backend.
- **A trained classifier that does not answer is now visible in the export.** When the
  section or paper classifier is configured but cannot load (core install without
  torch, failed download, a degraded serve resource) or errors during inference, the LLM
  classifies instead; the JSON was indistinguishable from a healthy run. The section path
  now records `section_classifier_degraded` in `processing_warnings` for every such
  case (previously only inference errors), and the paper path records
  `Metadata extraction WARNING: paper classifier degraded (<reason>)` — the exception
  type only, never document text.


- **Job results are bounded by size, not only by count.** `bibr serve` kept every completed
  result as a live dict and evicted only beyond `JOBS_MAX_RETAINED` (128), so a run of large
  exports could hold hundreds of megabytes for an hour. The result is now rendered once at
  completion (the bytes `/result` serves) and the store evicts oldest-first until both the
  count and the new `JOBS_MAX_RETAINED_BYTES` budget (default 256 MiB; `0` disables) fit;
  the newest result is always kept, so an export larger than the budget can still be
  fetched once.
- **The MCP chew tools are under upload admission, and a 50 MiB file fits.** The admission
  middleware only knew `/papers/extract` and `/papers/jobs`, so any number of `/mcp` calls
  could hold their bodies and decoded bytes in API memory and dispatch straight to the
  worker; and because `chew_paper` carries its file base64-encoded, LitServe's 51 MiB body
  cap refused a 40 MB PDF before the advertised 50 MB check. A large `/mcp` body now holds
  a `PIPELINE_MAX_ACTIVE_UPLOADS` slot while it is received, both chew tools take a spool
  slot through the persist and an inflight slot for the extraction itself — matching
  `POST /papers/extract`, so a running pipeline no longer refuses uploads the server has
  capacity to accept (a `server busy` tool error when none is free), the outer body cap grows to
  fit a full-size file in base64 when MCP is enabled, and an oversize body gets a `413` that
  explains the arithmetic before a byte is read.
- **`bibr serve` logs are configured — in both processes.** The CLI returned before its own
  logging setup, so `bibr.*` INFO records were dropped, warnings fell through
  `logging.lastResort` unformatted and unscrubbed, metering emitted nothing without
  `METER_LOG_PATH`, and the spawned inference worker never installed the metering handler,
  losing every per-extraction record with LLM token usage. Each process now installs one
  formatted, secret-scrubbed stderr sink (`SERVE_LOG_LEVEL`, default `info`), uvicorn and
  LitServe records ride it, and metering goes to stderr or, when configured, only to the
  JSONL file — from the worker too.
- **A born-digital window no longer starts an OCR engine it will not use.** OcrStage waited
  for the engine before counting the regions that would call it, and the automatic `paddle`
  chain was started before layout to key an OCR cache that is off by default. The count
  now comes first and, when native text covers every region, no engine is started or
  awaited; with `CACHE_OCR` off the automatic chain starts after native text is known.
  Captions, table titles and formula numbers still go through OCR by design.

- `bibr doctor` now reports a missing system **libmagic** as its own named check, and
  `bibr.input.validate` imports the `python-magic` binding defensively instead of at
  module scope. libmagic is a system library a `pip install` cannot supply, so a fresh
  macOS/Linux setup died with a bare "failed to find libmagic" during `bibr setup`'s test
  extraction — and the import failure took down `import bibr` wholesale, so `doctor` could
  not run to diagnose it. The error now names the platform's install command
  (`brew install libmagic`, `apt install libmagic1`, `dnf install file-libs`). (#64)
- A managed local server whose port is held by an unrelated process now fails with a
  message naming the port, instead of spawning a subprocess that cannot bind it and dies
  with an unrelated-looking startup crash. The pre-spawn guard treated "listener with an
  unusable /v1/models" the same as "port free"; it now confirms the port is genuinely
  held with a TCP connect before reporting a conflict. (#82)

- LLM retries now acquire their own rate-limit slot. Only the first attempt of each logical
  call took one, so a retry storm spent budget it never acquired — precisely when the
  provider was already rate-limiting and, with Redis configured, when the shared limiter is
  meant to hold the whole fleet back.
- A missing `CROSSREF_API_EMAIL` now warns with the concrete rates: without it Crossref's
  anonymous pool caps the client at 60 RPM, so a configured `CROSSREF_RATE_LIMIT_RPM=200`
  was silently a third of that (~81s of an 80-reference paper's 120s enrichment budget).

### Changed

- Release preparation supports a manual rehearsal on `main` that tests and validates
  the distributions without publishing. PyPI uploads use Trusted Publishing on a
  GitHub-hosted runner and stay disabled until `PUBLISH_PYPI=true` is explicitly set.
- Shorten the README, keep the illustrated banner, and link to detailed guides.
  Add a draft LLM-use disclosure and clarify extraction accuracy limits and the
  current focus on English-language social science papers.
- The README opens with a paper-cream banner with square corners and no outer border.

- **The launch export uses schema 11.0 (breaking).** `schema_version` is at the root;
  `info` becomes `metadata`, `info_match` becomes `metadata_match`, and input file identity
  moves to `source`. Root `affiliations` becomes `affiliation`. Telemetry moves under
  `extraction`: engines, settings, timings (`stages` and `total_seconds`), usage (`totals`
  and per-label/provider/model `breakdown`), enrichment, diagnostics, identity receipts,
  warnings, and optional regions/trace. Validation findings live in `validation.issues`.
  `xref[].xref_id` becomes `target_id`; equations and funding gain explicit IDs;
  table cell contents are string grids. Match-table structured `authors`/`editors` become
  singular `author`/`editor`. The v10 output mode is retired; core checkpoints and enrichment
  sidecars reject older schema versions. The evaluation tools still read frozen v10 gold
  alongside v11 predictions without changing the scoring rules.
- **MCP Python SDK v2**, locked to 2.2.0. The server uses `MCPServer` and the public HTTP
  lifespan/idle-timeout API. Paper tools run on the event loop and keep stores isolated
  across initialized clients, including clients sharing a bearer key. HTTP clients negotiate
  the session-based 2025-11-25 protocol, which the chew/query workflow requires; automatic
  v2 clients fall back from sessionless discovery. Upload limits account for base64 overhead.

- Evaluation, aspect scoring and the benchmark harness now share `metrics_version=6`.
  The benchmark headline author score uses full printed names; family-name-only scores
  remain available as diagnostics. Re-score older benchmark records before comparing them.

- The LLM rate-limit slot is now acquired once inside `_invoke_structured`, below the cache
  check, instead of separately at each of the twelve call sites. A cache hit spends no
  provider quota, so it no longer waits on the budget that exists to protect that quota —
  previously a fully-cached corpus re-run was still paced at `LLM_RATE_LIMIT_RPM`. Live
  calls are unaffected: still one slot per dispatched request, plus one per retry.
- **The install extras are reorganised around that runtime.** `onnxruntime`, `tokenizers`,
  `huggingface-hub`, `scikit-learn` and `joblib` move into the core dependencies, so a
  plain `pip install bibr` runs the whole HTTP-service path — OCR and the LLM over HTTP,
  every bibr-owned model through ONNX Runtime — with no `torch`, `transformers` or OpenCV
  in the environment. The PyTorch stack is now the **`torch`** extra (training parity,
  Apple MPS, `torch.compile` on the serve layout model, transformers OCR, the CRF
  reference segmenter, and the fallback runtime); **`ml` is kept as an alias for it**, so
  existing installs, Dockerfiles and `bibr setup` plans are unaffected. `all` now bundles
  `batch,cache,demo,mcp,torch`. The two OpenCV calls in `bibr/ocr/image_processing.py` are
  Pillow/numpy.

- **The CLI stops treating a missing `torch` as a broken install.** `bibr doctor` reports
  the ONNX Runtime execution provider as the device instead of failing, and calls
  `seg=geom, parse=ner` healthy on a core install; only `REF_SEG_STRATEGY=crf` (torch-only,
  no ONNX export) and an explicit `ML_RUNTIME=torch` without torch still fail. `bibr chew`
  no longer refuses PDFs when OpenCV is absent — cv2 is reachable only through the torch
  layout path — and `--dry-run` names the ONNX provider it would use.

- **Enrichment's network wait overlaps the extract stage.** When enrichment is on, the
  enrich stage's up-front round-trips (resolver health probe and title searches, the
  Crossref bulk DOI lookup) start as soon as the references are parsed — while citation
  linking and structured-integrity LLM calls are still running — instead of strictly after
  extraction. `enrich_references` consumes the
  `EnrichmentPrefetch` when the pipeline hands it one and is unchanged otherwise; the core
  checkpoint still sees unenriched references, the enrichment stage's accounting is
  unchanged, and every path that does not enrich cancels the task. `extraction.timings`
  gains `enrich_prefetch` (its wall time; excluded from `total_seconds`).
- **Crossref reference enrichment is opt-in.** `CROSSREF_ENRICH` now defaults to `false`:
  a plain `bibr chew`, `bibr.chew()` or `POST /papers/extract` no longer calls Crossref or
  the resolver, `bib_match` stays empty, and `extraction.crossref_enrich` reports the
  effective per-run value. Enrichment was a network fan-out that added seconds of serial
  wall time per paper for every caller, including those that never read `bib_match`.
  Deployments that relied on the old default must set `CROSSREF_ENRICH=true` (or pass the
  per-run switch above); `bibr setup` now asks before writing it, and only offers
  consolidation once enrichment is on.

- **`bibr serve` keeps CPU-bound work off the shared event loop.** One LitServe worker runs
  with `enable_async=True`, so synchronous CPU inside a coroutine is head-of-line blocking
  for every co-resident request. Post-parse, citation linking and OCR post-processing now
  offload to a thread like their neighbouring stages (40.0 ms → 5.2 ms loop-tick latency for
  this class of work), four exact necessary-condition prefilters remove ~52 ms/paper of
  regex sweeps outright, and OCR crops moved inside the region semaphore (`Image.crop` is an
  eager copy; every crop of every page was held at once, ~1 GB at 8 in-flight requests).
- **The serve container image ships the `mcp` extra.** `Dockerfile.serve` now installs
  `bibr[mcp]`, so `MCP_ENABLED=true` on the Compose stack mounts the remote MCP endpoint
  without a custom build. The dependency is inert unless enabled.
- **CI runs for `main` only.** The retired February `dev` branch no longer triggers the
  suite on push, and pull requests can no longer target it.
- Removed unsupported comparative accuracy claims from the public documentation.
- **Every Hub-loaded model is pinned to a commit.** PP-DocLayoutV3, the section and paper
  classifiers and the default `sat-6l-sm` sentence segmenter loaded `main`, so a hub
  push could change extraction output between two runs of the same bibr version. Their
  audited commits are now the defaults (`LAYOUT_MODEL_REVISION`,
  `ML_SECTION_CLASSIFIER_REVISION`, `ML_PAPER_CLASSIFIER_REVISION`,
  `WTPSPLIT_MODEL_REVISION`; set any to `main` to track the head), `Dockerfile.serve`
  bakes the same revisions, and `scripts/prefetch_segmenter.py` accepts `--revision`.
- **The managed vLLM pin moves to 0.26.0** (`vllm` extra and the `uv tool run` bootstrap).
  It closes GHSA-87x5-vmc3-756j (completion prompt lists fanning out into unbounded engine
  requests) and drops `diskcache`, whose unfixed advisory bibr had been carrying as an audit
  exception; torch stays at 2.11.0. The lock resolves cleanly and the extra installs;
  serving with 0.26.0 has not yet been exercised on a GPU.
- **`LIMITATIONS.md` is current again** (native-format inputs, the `ner` default, the
  classifier-degraded warnings, single-tenant serve/MCP, and which benchmark numbers are
  held-out), and the local model registry's sizes were re-verified against the Hub.

- Removed ignored/no-op config names: `LLM_VLLM_MLX_CACHE_MB`, `LLM_BATCH_PROVIDER`;
  `OCR_API_HOST`, `OCR_API_PORT`, `OCR_CONFIG_PATH`, `OCR_ENABLE_LAYOUT`, `OCR_API_PATH`,
  `OCR_API_MODE`; and the reserved `ML_ENABLED`, `ML_SECTION`, `ML_REF_SEG`, `ML_REF_PARSE`,
  `ML_SECTION_ACCEPT_THRESHOLD`, `ML_SECTION_FLAG_THRESHOLD`, `ML_SECTION_REPO_ID`,
  `ML_REF_SEG_REPO_ID`, and `ML_REF_PARSE_REPO_ID`. These names are ignored if left in
  existing config and should be removed. External deployment/Compose and bundled-SGLang
  scope are unchanged.
- OCR disk cache format 7 removes the retired layout-toggle key; existing format-6 entries
  incur a one-time cache miss and rebuild.
- `OCR_MAX_CONCURRENT_REGIONS` now binds the single-machine OCR path, which previously
  ignored it and capped every run at `OCR_CONCURRENT_REGIONS_PER_FILE` (6). Against the
  managed `paddle-vllm` runtime — the Linux/CUDA default — that left its vLLM server
  (launched with `--max-num-seqs 12`) under-subscribed; it now runs at the server-wide cap
  (16 by default). Files still run one at a time, so page-image RAM is unchanged. Engines
  whose prefill serializes on the device (MLX, llama.cpp) keep the per-file cap, and the
  Apple Silicon auto-tune to 1 is unaffected.
- Crossref enrichment now prefetches every DOI-bearing reference in one
  `/works?filter=doi:...` query (up to 50 DOIs per request) before the per-reference
  fan-out, instead of spending one rate-limited request per DOI. The prefetch seeds the
  same response cache the per-reference path reads, so matching, consolidation and
  provenance are unchanged; only DOIs the bulk query returns are seeded, so a DOI Crossref
  does not know still takes its own lookup and still 404s rather than falling through to a
  bibliographic search. Disable with `CROSSREF_BULK_DOI_LOOKUP=false`.
- **Removed `PIPELINE_WORKERS_PER_DEVICE`.** `bibr serve` now pins exactly one inference
  worker in `build_server()`. There is no measured configuration where a second worker won:
  each worker gets its own `GpuBatcher` (so GPU batches shrink as workers rise) on top of
  duplicating the model weights and CUDA context, costs ~1.5 GB RSS (~570 MB of that in
  imports alone, before any model loads), and parallelizes only GIL-bound Python — the heavy
  CPU stages already use every core from one process, and the process-global pdfium lock it
  would have relieved is under 1% of a paper's wall clock (~10 ms/page render plus a
  comparable inspection pass). Left in an existing config the name is ignored, not rejected,
  but it should be deleted. Scale with `PIPELINE_MAX_INFLIGHT_REQUESTS` and the batch-timeout
  settings instead. `cap_inference_threads`, which existed only to divide cores among
  co-located workers, is removed with it; torch now uses its own default thread count, which
  on a hyperthreaded host is typically physical rather than logical cores.
- A managed local LLM server (`--llm local` on CUDA or Apple Silicon) auto-raises
  `LLM_RATE_LIMIT_RPM`, unless set explicitly. The 60 default guards a cloud provider's
  quota; against a server bibr owns it capped bulk runs near 8-12 papers/min regardless of
  hardware.

### Security

- Remove the unused Accelerate dependency from the PyTorch extras and lockfile,
  eliminating CVE-2026-69112 from supported bibr installations. Existing environments
  need a locked sync or rebuild to remove the previously installed package.
- **A configuration error no longer prints your API keys.** `ConfigurationError` rendered
  pydantic's `input` payload; for a model-level validation failure that payload is the whole
  merged settings mapping, so one bad value printed every key in the environment to stderr
  and into any log collecting it. Model-level errors now omit the input, and a secret-named
  field's value is masked wherever it appears.
- **`MCP_URL_ALLOWED_HOSTS` accepts the form the docs give.** As a bare `list[str]`,
  pydantic-settings JSON-decoded it, so `MCP_URL_ALLOWED_HOSTS=arxiv.org,zenodo.org` failed
  startup outright — in practice no deployment had the `chew_url` SSRF allowlist on. The
  comma-separated and JSON forms both parse now, here and for the CORS lists.
- **No credential literals in the tree, and CI now scans for them.** Six tracked scripts
  and a notebook carried a metacheck platform API key as a string; they read it from the
  environment now (`PLATFORM_API_KEY`, `METACHECK_PLATFORM_API_KEY` for the `data/`
  scripts). A required gitleaks job scans the checked-out tree and the commits every pull
  request introduces, alongside Semgrep's tree-only secrets pack; `.gitleaks.toml` holds
  the allowlist of documented placeholders and test fixtures. The same scan runs as a
  pre-commit hook over the staged diff.

### Added

- **Structured reference names alongside the verbatim strings.**
  `bib[].authors` and `bib[].editors` stay exactly as printed; new `bib[].author` and
  `bib[].editor` carry a best-effort split into `{family, given, suffix}`, or a `{literal}`
  fallback for corporate and unsplittable names, and are `null` when there was nothing to
  split (never `[]`). Every emitted value is a substring of the verbatim string, so a consumer
  can always fall back to it. `author[]` gains an optional `suffix`. Included in schema 11.0.
- **A machine-readable JSON Schema of the export** is committed at
  `docs/schema/bibr-export-v11.schema.json`, generated from the pydantic export models by
  `scripts/generate_schema.py`. A test fails when the file drifts from the models, and its
  `required` list is derived from the exporter's own omit rules (`OMITTABLE_ROOT_KEYS`), so the
  artifact can never call an always-present table optional.
- **Opt-in LLM response cache** (`CACHE_LLM=true`, directory `CACHE_LLM_DIR`, default
  `$XDG_CACHE_HOME/bibr/llm`). Structured responses are cached on disk keyed by model,
  response schema, system prompt, user text, per-task `max_tokens`/`reasoning_effort`, and
  transport mode — so an entry can only serve a request that would have produced it. A hit
  costs no tokens; a miss, a stale entry, or an unwritable cache directory all fall through
  to a live call, so nothing about correctness depends on it. Re-running a corpus after a
  parser change (or an evaluation sweep over the same papers under different non-LLM
  settings) now pays for its LLM work once instead of every time. Off by default, like the
  OCR disk cache. Note the key canonicalises the per-call `uuid4` prompt-injection fence
  boundary, which 10 of the 13 call sites mint fresh each call — without that the same
  logical request would hash differently on every run and never hit.
- **`bib[]` carries the five reference fields the parser tagged and the decoder threw
  away (export schema 10.8).** The NER parser's 39-tag BIO scheme has covered `ARXIV`,
  `PMID`, `SERIES`, `ACCESS_DATE` and `NOTE` since v4, but `map_fields_to_paper_ref` had
  no target for any of them, so every predicted value was discarded at decode — `PMID`
  reaches 0.947 F1 on the JATS-supervised corpus and reached nothing else. They are now
  `PaperReference` fields (`arxiv`, `pmid`, `series`, `access_date`, `note`), exported
  verbatim as printed, and a test asserts no field type can be tagged and silently
  dropped again. Output from the shipped `bibr-parser-v4-5-gold` is unchanged in
  substance — its training corpus had no examples of any of the five, so it emits none —
  and the fields are explicit nulls. The LLM reference schema is deliberately *not*
  widened: the fields are removed from the JSON schema both LLM paths read, because the
  NuExtract template is qualified against a fixed shape and the LFM2.5 student was
  distilled on prompts embedding this exact schema.
- **A torch-free core: bibr's four local models now run on ONNX Runtime.** The layout
  detector, the section and paper classifiers and the ModernBERT+CRF reference parser each
  ship an `onnx/` bundle (graph, a `bibr_onnx.json` contract carrying preprocessing
  constants, label classes and CRF parameters, and the exact tokenizer) alongside the
  PyTorch weights at the same pinned revision. `ML_RUNTIME=auto|onnx|torch` chooses:
  `auto` prefers the ONNX bundle, falls back to PyTorch when the bundle is absent and
  `torch` is importable, and otherwise raises a `ConfigurationError` naming the model and
  the fix. `scripts/export_onnx_*.py` rebuild the bundles and check parity against the
  PyTorch classes; `bibr/ner/crf_numpy.py` is a numpy Viterbi decoder so the parser needs
  no `pytorch-crf`, and `bibr/utils/onnx_tokenizer.py` tokenizes through `tokenizers`
  alone. Layout's PyTorch weights live in a third-party repo, so its ONNX artifact has its
  own `LAYOUT_ONNX_MODEL_ID` / `LAYOUT_ONNX_REVISION`, published as
  `scienceverse/bibr-layout-onnx`. All four bundles are on the Hub and pinned, so a core
  install — 1.0 MB wheel, 677 MB venv, no `torch`, `transformers` or OpenCV — downloads
  them on first use with nothing to configure.

- **`JOBS_STORE=redis` shares async-job state between bibr-serve replicas.** Job status,
  results (zlib-compressed, under their own key) and the active-job cap move into Redis,
  so several `bibr serve` instances behind a load balancer answer status/result polls for
  each other's jobs, and `JOBS_MAX_ACTIVE` / `JOBS_MAX_RETAINED` /
  `JOBS_MAX_RETAINED_BYTES` bound the whole deployment. Uploads and execution stay on the
  replica that received the upload, and every job status now reports that `replica`.
  Admission is one Lua script (no cap race between replicas); every Redis call is bounded
  by the `REDIS_*_TIMEOUT_SECONDS` budgets; an unreachable store answers
  `503 {"detail": "job store unavailable"}` on the job routes and `jobs_store: error` on
  `/ready`; a replica lost mid-job frees its cap slots after a 24 h safety TTL. New
  settings: `JOBS_STORE`, `JOBS_REDIS_URL` (falls back to `REDIS_URL`), `JOBS_KEY_PREFIX`,
  `JOBS_REPLICA_ID`. The in-process store is unchanged and remains the default
  (`bibr.serve.jobs.JobStore` is now the protocol; the class is `MemoryJobStore`).
  Handing queued work to another replica (a shared queue) is documented as a follow-up.
- **Front-role classifier for front matter.** `bibr/extract/front_role.py` loads a small
  gradient-boosted bundle (`ML_FRONT_ROLE_MODEL_ID`, defaulting to the published
  `scienceverse/bibr-front-role-v1` at a pinned revision) that scores every OCR
  region as title / byline / affiliation / abstract / keywords / doi_line / masthead /
  heading / ref_header / body / other from page-relative geometry, relative font size and
  script-independent text shape. Front-matter ownership uses the scores as additive
  evidence (a model byline survives the English byline shape and the 45-word cap, a model
  title seeds non-Latin records, a confident masthead cannot root a record) and
  `RefLocator` accepts a model `ref_header` heading in any language. A title seed the model
  confidently types as something else keeps its title role and loses only the right to root a
  *second* record (`ML_FRONT_ROLE_RECORD_ROOT_CONFIDENCE`, default `0.9`) — boxed headers
  like `Correspondence` and `A R T I C L E I N F O` score `heading` at 1.00 and otherwise cut
  a page's real title away from its own abstract. The model is trained from publisher JATS projected onto cached OCR regions;
  see `docs/guides/classifiers.md`.

- **`bibr batch` — a first-class, resumable corpus runner.** Takes manifests (one path per
  line, `#` comments), directories (recursive) or files, writes `<out>/<paper_id>.json` per
  paper and an append-only `<out>/outcomes.jsonl` ledger — one line per attempt with
  status, error code and stage, timings, per-stage times, LLM tokens, reference and match
  counts, warning frequencies, bibr version and build sha. Re-running the same command
  resumes (`ok` skipped, `failed` skipped unless `--retry-failed`, `--force` for all;
  interrupted papers run again by default); `--limit`, `--shuffle`/`--seed` and
  `--deadline` shape a leg. Locally it feeds one warm pipeline in `--batch-size` chunks
  with every `bibr chew` option; with `--serve-url` it drives a `bibr serve` job API with
  adaptive concurrency (429 drops in-flight to `--min-concurrency`, 5xx/connection errors/
  upstream outages retry with backoff, successes grow back toward `--max-concurrency`) and
  a graceful Ctrl-C. `bibr batch report <out>` (or `--json`) summarises a ledger: ok/failed,
  throughput, latency percentiles, stage-time shares, tokens, match rate, failure and
  warning breakdowns; every run ends with the same table. `run_info.json` records the
  options, the serve build and a secret-redacted settings snapshot. `bibr chew` gains
  `--include-regions` as an alias of `--regions`. Guide: `docs/guides/batch.md`.
- **A per-run switch for reference enrichment.** `bibr chew --crossref` (mutually
  exclusive with `--no-crossref`), `bibr mcp --crossref`, `bibr.chew(..., crossref=True|False)`,
  the `crossref=true|false` multipart field on `POST /papers/extract`, and the `crossref`
  knob on the serve MCP `chew_paper`/`chew_url` tools all force enrichment on or off for
  that run, overriding `CROSSREF_ENRICH` either way. `RunConfig.crossref` is tri-state
  (`None` follows the setting) and resolves through `RunConfig.enrichment_enabled(settings)`;
  the serve response cache keys on the effective value, so an enriched and an unenriched
  result for the same file never collide. `bibr chew --dry-run` names why enrichment is
  off and how to turn it on.

- **`BIBR_DISABLE_DOTENV=1`** makes every settings model ignore `./.env` and `~/.bibr/.env`
  (the process environment still applies). `python -m benchmarks run --tool bibr` refuses
  to start while either file exists unless it is set, so a run's recorded configuration is
  the profile plus the environment and nothing a developer's `.env` slipped in.
- **`bibr.local-default` benchmark profile** (`geom` segmentation + `ner` parsing, what a
  fresh `bibr setup` runs) next to the LLM-parse `bibr.default`, so the install default
  can be promoted as its own row.

- **`bibr mcp` — MCP server for agents** (new optional `mcp` extra, included in `all`).
  Exposes extraction as Model Context Protocol tools over stdio: `chew_paper` /
  `load_paper` register a paper and return a compact `bibr inspect`-style summary, then
  `get_metadata`, `get_sections`, `get_text`, `search_text`, `get_references`,
  `get_reference_citations`, `get_tables`, `get_figures`, and `save_paper` query the
  stored export in slices sized for an agent's context. One warm pipeline serves the
  whole session (models load once), extraction progress streams as MCP progress
  notifications, and pipeline options are fixed at server start via a subset of the
  `bibr chew` flags. Register with e.g. `claude mcp add bibr -- uv run bibr mcp`; see
  the new [MCP server guide](https://bibr.org/guides/mcp/).
- `Chewer.chew` / `achew` (and `chew_file` / `achew_file`) accept a `progress=` tracker
  (`bibr.pipeline.progress.ProgressTracker`, e.g. `RichProgress`) to observe stage
  transitions and per-region OCR progress from library code.
- **Remote MCP on `bibr serve`** (`MCP_ENABLED=true`, requires the `mcp` extra): mounts a
  streamable-HTTP Model Context Protocol endpoint at `/mcp` with the same chew-then-query
  tool surface as `bibr mcp`. Gated by the existing bearer auth; extraction rides the
  regular serve inference dispatch (resident worker models, admission control, size caps —
  no second pipeline). `chew_paper` takes base64 file content plus per-call
  `start_page`/`end_page`/`refs`/`consolidate` options; the filesystem tools
  (`load_paper`/`save_paper`) are not exposed remotely, and papers are held per MCP
  session, capped by `MCP_MAX_PAPERS_PER_SESSION` (default 16). See the
  [MCP server guide](https://bibr.org/guides/mcp/).
- **`chew_url` MCP tool** on both servers: extract a paper straight from a public
  `https://` URL. The download is SSRF-guarded by the new `bibr.utils.safe_fetch`
  (HTTPS/443 only, every DNS answer must be public unicast, the connection is pinned to
  the validated IP with TLS SNI/verification kept on the hostname to defeat DNS
  rebinding, redirects re-validated per hop, size-capped under a deadline). Capped at
  100MB on `bibr mcp`; on `bibr serve` it uses the upload size limit and rides the same
  inference dispatch, with `MCP_URL_ALLOWED_HOSTS` to pin hosts and
  `MCP_CHEW_URL_ENABLED=false` to remove the tool.

## [0.4.0] - 2026-07-26

Consolidates roughly five weeks of work since 0.3.0: a new default OCR engine
(PaddleOCR-VL), mature local-LLM runtimes across CUDA / Apple Silicon / Windows,
native JATS/HTML/ePub input, a rebuilt reference pipeline, trained
section/paper-type classifiers on by default, a much richer extraction schema
(v10.7), resolver-based enrichment, a config-preset system, a full CLI/UX
overhaul, and a security-hardening pass.

### Added

**OCR**
- **PaddleOCR-VL is the new default OCR engine** (`OCR_BACKEND=paddle`), with PP-DocLayoutV3 layout detection. Backends: `paddle` (default), `paddle-vllm` (GPU/vLLM), `paddle-rapid-mlx` / `paddle-mlx-vlm` (Apple Silicon), and `paddle-http` (external). Includes OTSL table decoding, formula canonicalization, and incomplete-table recovery.
- GLM-OCR retained as an alternative family: `glm-mlx` / `glm-rapid-mlx` (Apple Silicon), `glm-llama` (Windows default; llama.cpp), `glm-http` (external).
- **Cloud vision-LLM OCR** backends — `gemini`, `openai`, `anthropic` (via Instructor).
- **Native PDF text bypass** (on by default) — regions backed by a good PDF text layer skip OCR, with a printable-ratio corruption gate that falls back to OCR.

**Local LLM runtime**
- **`--llm local`** auto-resolves a managed, self-hosted OpenAI-compatible server: managed **vLLM** on CUDA, **vllm-mlx** (continuous batching) on Apple Silicon, **`--llm rapid-mlx`**, and **`--llm llama-cpp`** for Windows / low-VRAM (6 GB+) GPUs. NuExtract3 is the default local extraction model, chosen from a curated hardware-detected model registry.

**Input formats**
- **Native JATS XML, HTML/`.htm`, and ePub ingestion** — parsed natively; skip OCR and core LLM extraction, like DOCX.

**References**
- **Reference segmentation rebuilt** around a local **geometry GBM (`geom`, now the default, ~free)** with a confidence-gated LLM-anchor cascade; CRF, region, and pure-LLM strategies remain selectable. Segmentation and parsing are decoupled via `REF_SEG_STRATEGY` / `REF_PARSE_STRATEGY` (CLI `--refs` / `--ref-seg`).
- **Local NER reference parser is the default** (`--refs ner`); `--refs llm` gives full-precision batched LLM parsing; **`--refs off`** skips reference extraction entirely.
- Deterministic **merged-reference splitter** (on by default), leading-reference salvage from truncated LLM batches, Vancouver year/container backfill, and under-extraction warnings (vs in-text citation count).

**Trained classifiers (on by default, LLM fallback only on low confidence)**
- **Context-aware section classifier (v3/v4)**, loaded from HF Hub, with a positional sanity pass.
- **Paper-type** and **OECD research-domain** classifiers.

**Extraction & schema (v10.7)**
- **Research-integrity mining** — data/code-availability & ethics statements, structured funding, and CRediT author-contribution roles.
- **Structured affiliations** and **paper self-identity** (journal, volume, issue, pages, ISSN, publisher, date, license, self-DOI match).
- Figure/table **captions**, an extraction **provenance** block, **per-label LLM token usage** (`llm_usage_by_label`), non-fatal **`processing_warnings`**, and an **output validation gate**.

**Enrichment**
- **Optional resolver-first enrichment** via **bibr-resolver** (`BIBR_RESOLVER_*`) — one `sources` query spanning OpenAlex + Crossref, short-circuiting on a clean resolver miss — layered on the default Crossref enrichment. Two-tier Crossref cache (in-process LRU → shared Redis). Optional **consolidation** of accepted matches into `bib` (`CROSSREF_CONSOLIDATE=off|fill|replace`, `--consolidate`). Title-less (Nature/Science-style) reference matching by fingerprint.

**Config presets**
- **`bibr preset`** subcommands + a **`--preset`** flag and `PresetManager` for named JSON config profiles; `~/.bibr/.env` fallback when the CWD has none.

**CLI / setup**
- **Unified terminal design system** across all commands; **`bibr config`** (show/path/set/example, always-redacted), **`bibr inspect`** for extraction results, **`chew --dry-run`** resolution preview, and **`--no-llm`** structural-only mode.
- **Setup wizard redesigned** — hardware-detected plan preview before installing, local-LLM onboarding, save-as-preset, and an end-to-end smoke extraction on a shipped synthetic sample.

**Serve**
- **Async job API** with per-request usage metering, **GPU micro-batching** for safe single-worker concurrency, **gzip** responses (~8× on paper JSON), bearer-token auth gating all non-probe routes, per-request `refs`/`ref_seg` overrides, and an opt-in OCR disk cache.

**Library API**
- **`bibr.chew()` / `achew()`** (single file, directory, or list) returning a `Result` with `.df` / `.records` views and per-file `ChewFailure`; a **`Chewer`** warm-pipeline session; a typed paper-export model; and isolated `Settings` on the library APIs.

### Changed
- **Default OCR engine switched from GLM-OCR to PaddleOCR-VL** (see Added).
- `OCR_SGLANG_GPUS` renamed to `OCR_LOCAL_GPUS` (old name still accepted as an alias). The unused `OCR_LOCAL_MEM_FRACTION` setting was removed — it only configured the in-process SGLang engine.
- Recommended cloud LLM updated to **Gemini 3.5 Flash-Lite**.
- Reference-parse batch size default raised **5 → 15**; layout-detection batch **4 → 8**.
- Apple Silicon throughput defaults unlocked (higher default MPS concurrency/batch).
- Section classification is now trained-model-first (LLM only on miss / low confidence), using document-context snippets.
- Core install stays torch-free; heavy ML deps remain behind the `ml` extra.
- OCR cache hardened (correct model-profile keys, safer concurrent writes).

### Fixed
- **Metadata regressions:** single-article title/byline is no longer blanked by front-matter multi-item abstention; native NuExtract author extraction no longer returns schema-valid empty author lists when byline/CRediT evidence exists; deterministic LLM invalid-output is no longer misclassified as a retryable upstream failure.
- **Compound figures:** panels are grouped as parts of their parent figure instead of exploding into independent top-level figures and sections.
- **Extraction quality:** OCR NUL/surrogate scrubbing before tokenization, mangled section-header repair, masthead/internal-heading title rejection, DOI line-wrap bridging with self-DOI selection over funder/reference/footnote candidates, full-name author scoring, footnote/xref positional anchoring, and filtering of parenthetical-numeric equation false positives (author-year veto + equation-tag guard).
- **References:** never drop the leading reference; drop bare in-text citations that leaked into `ref_text`; remove running-header bleed.
- **Windows:** OCR cache and section-classifier download handling, symlink-failure fallbacks, and `llama.cpp` PATH discovery; low-VRAM llama.cpp path hardened.
- **Security hardening** (audit 2026-07-23): redact secrets from `Settings` repr / `model_dump`, CLI & serve logs, and `bibr doctor`; exclude API keys from cache fingerprints; enforce real-byte zip caps and reject spoofed file types; reject path-traversal DOIs before resolver/Crossref lookup; cap HTML input and upload-filename length; gate `/ready` detail; guard wildcard-CORS credentials; rotate the metering log; gadget-restricted joblib load for the geom segmenter.

### Performance
- Serve concurrency reworked around a single async worker (event loop unblocked, pipeline reused, GPU work micro-batched); `workers_per_device` default 2.
- Inference offloaded off the event loop (NER/GBM parse, native-text pdfium work, `gc.collect`); CUDA TF32/cuDNN autotuner and MPS float16 autocast for layout; per-page pdfium locks plus next-file render prefetch enable parallel file processing.
- Crossref/resolver caching (in-process LRU + Redis tier-2, `select=` field trimming, higher enrich concurrency when the resolver is enabled).

### Removed
- **SGLang removed entirely** — both the managed SGLang _LLM_ backend and the in-process `glm-sglang` _OCR_ backend, along with the `sglang[all]` dependency and the now-empty `local-cuda` extra. The pinned 0.5.12 line carried three unpatched critical advisories (unauthenticated RCE, pickle deserialization on a `0.0.0.0` socket, path traversal) and transitively pulled `diffusers` (two high advisories). Local LLM serving is vLLM / vllm-mlx / rapid-mlx / llama.cpp; GPU OCR is `paddle-vllm`. **Migration:** run your own SGLang server and point `glm-http` at it (`OCR_BACKEND=glm-http`, `OCR_BASE_URL=...`) — the bundled Compose `bibr-ocr` service still does exactly this.
- **Falcon OCR backend.**
- Dropping `sglang[all]` shed ~82 locked packages, removed the last mutually exclusive extras (so **`--all-extras` resolves again**), and made the `pillow` override unnecessary (it existed only for `moviepy`, a transitive SGLang dep).
- Dead code and unused dependencies — `spacy`, `rpy2`, the `metacheck` extra, legacy CRF model files, and transitional flat-name config shims.

## [0.3.0] - 2026-06-15

First tagged release of the rebuilt pipeline. The intermediate `0.2.0` tag was never published, so its notes are folded in here.

### Added
- **One-call Python API** — `bibr.chew()` / `bibr.achew()` process a single file, a directory, or a list of paths in one call, returning a `Result` with `.df` / `.records` views and `.ok` / `ChewFailure` per-file error handling. `Chewer` is a warm-pipeline session context manager. `from bibr import LocalPipeline, Pipeline, Settings` remains the lower-level entry point (lazy-loaded; no heavy deps at import time).
- **Reference segmentation rebuilt around LLM anchor-emit** — references are segmented by an LLM anchor pass (CRF fallback) then parsed in batches, replacing the retired rule splitter. Strategies are decoupled and configurable via `REF_SEG_STRATEGY` / `REF_PARSE_STRATEGY`; NER parsing is opt-in (`--refs ner`). The pipeline warns in `processing_warnings` on CRF seg-fallback and on suspected reference under-extraction (vs in-text citation count).
- **In-text citation (xref) linking + evaluation** — improved narrative and parenthetical citation parsing, plus automated checks for citation-linking behavior.
- **URL extraction (`url[]`)** — printed DOI links and web URLs are extracted, including reconstruction of line-wrapped URLs (CRLF and mid-word wraps) and support for balanced-paren DOIs.
- **Local LLM serving** — managed SGLang LLM server with `--llm local` auto-resolution; `LLM_MAX_CONCURRENCY` gate for single-device servers; `LLM_VLLM_MLX_EXTRA_ARGS` passthrough; opt-in merged core-metadata call (`LLM_MERGED_CORE_METADATA`); schema-envelope unwrapping for small-model structured output.
- **Crossref consolidation** — optionally merge accepted Crossref matches into `bib` at export via `CROSSREF_CONSOLIDATE=off|fill|replace`, the `--consolidate` CLI flag, the `consolidate=` chew option, and a serve form field.
- **Scoped hierarchy (v5-lite)** for correct section nesting in multi-study papers.
- **Lead-reference recovery** from the PDF text layer for references the layout model drops.
- **Per-paper LLM token-usage export** (`llm_usage`).
- **MiniLM section classifier (v2)** on by default, with LLM fallback only on miss or low confidence.
- **`bibr_release`** stamped on every serve response `info`.
- **Saved-export evaluation** — scoring helpers compare extracted fields with independently prepared reference JSON.
- **CLI setup polish** — LLM credential preflight, ref-strategy knob in the setup wizard and doctor, `--refs` surfaced in help and `bibr demo`.
- **JSON v10 schema** — top-level shape change (`figure` replaces `fig`, drops `study`, adds `bib_match`). v10.1 moves `ocr_config` and `processing_warnings` to top-level so `info` is scalar-only (R consumers can `as.data.frame(info)`). Adds `ocr_config` block, `BibAuthorExport` author records in `bib_match`, section `level` field, and backfill of empty bib fields from high-confidence external matches.
- **`include_regions` toggle** (default off) for the large `_regions` layout debug payload — CLI `--regions`, the `include_regions` form field, `Paper.export_to_json(include_regions=...)`, `RunConfig.include_regions`. Reduces output size when diagnostics are not requested.

### Changed
- **Core install is now torch-free** — heavy ML dependencies moved to an optional `ml` extra, ML imports degrade gracefully, and OCR exports are lazy.
- **LLM client migrated from LangChain to Instructor**, with multi-provider support (Google, OpenAI, Anthropic, Groq, Ollama) through a single Instructor factory.
- **CLI flag renames**: `--ocr-backend` → `--ocr`, `--llm-backend` → `--llm`. All CLI unified under the `bibr` namespace.
- **Settings restructured** into sub-models: read via `Settings.ocr.backend`, `Settings.llm.provider`, etc. Env vars stay flat (`OCR_BACKEND`, `LLM_PROVIDER`).
- Reference parse batch size default raised 5 → 15.

### Fixed
- Extraction and structure: OCR wide-letter-spacing collapse before segmentation, repeated running-header demotion, mid-word DOI line-wrap bridging, DOI rescue from publisher `/doi/` URLs and clean `doi:` tokens, page-1 `TC` badge-glyph stripping, fabricated-abstract suppression on abstract-less commentaries, software/dataset title and book-edition handling, bracket-citation retention.
- xref parsing: nested group-cites, narrative colon-page and curly-apostrophe possessive cites, year-less back-references, et-al disambiguation, harvested-year constraints, parenthetical cap recovery.
- Robustness and security: pdfium lock in validation, DOCX zip-bomb ceilings, pdfium handle cleanup, CUDA gating by compute capability, per-file pipeline errors on resource-init failure, `401` responses carrying `WWW-Authenticate` + CORS, CVE-driven torch bump.
- CLI: batch output directories with dotted names are no longer misread as file suffixes.

### Performance
- Crossref works/search LRU cache; native-text pdfium work moved off the event loop; next-file page render prefetched during layout detection; serve `workers_per_device` default raised to 2.

### Removed
- **SSE streaming endpoint** `POST /papers/extract/stream`. The synchronous `POST /papers/extract` is the only paper-extraction endpoint.
- LibreOffice-based DOCX conversion path. `.docx` is parsed natively via `python-docx`; `.doc` (legacy Word) is no longer supported — convert to `.docx` first. Drops `DOCX_BACKEND`, `LIBREOFFICE_TIMEOUT_SECONDS`, the `WITH_OFFICE` build arg, and `bibr.clients.libreoffice.LibreOfficeClient`.
- `bibr-serve`, `bibr-setup`, `bibr-demo` console scripts (replaced by `bibr serve` / `setup` / `demo` subcommands).
- LangChain dependency; legacy rule reference segmenter (moved to `evaluation/`).
- Empty `bibr/_vendor/` package and orphan top-level `ocr/Dockerfile`.
- `debug_samples/`, `metacheck_integration/`, `prereg.json`, and tracked `notebooks/incest.json` artifact data.

## [0.1.3] - 2026-03

### Added
- **`bibr chew` CLI**: process PDF/DOCX files directly without an external OCR server or serve deployment. Includes in-process OCR via SGLang (NVIDIA CUDA + Apple Silicon MPS), sequential GPU model loading with configurable memory management (`aggressive`, `balanced`, `keep_all`), and support for external OCR servers via `--ocr-url`
- `[local]` optional extra: `uv sync --extra=local` installs SGLang for in-process OCR
- `BibType` enum with standard BibTeX entry types (article, book, inproceedings, incollection, etc.)
- `booktitle` field on `PaperReference` for book chapters and proceedings papers
- LLM extraction of 6 new reference fields: `last_page`, `issue`, `publisher`, `editor`, `booktitle`, `bibtype`
- Non-destructive Crossref backfill: enrichment now populates empty fields (DOI, volume, issue, pages, publisher, ISBN, ISSN, booktitle, bibtype)
- `BibTypeEnum` in Pydantic schemas for validated LLM bibtype output
- API key authentication middleware (`X-API-Key` header, backward compatible)
- In-memory per-IP rate limiting middleware with configurable window and request count
- Trivy vulnerability scanning for Docker images in CI (table + SARIF upload)
- SSE streaming endpoint (`POST /papers/extract/stream`) for real-time pipeline progress
- Study design classification: LLM-based (RCT, Retrospective Cohort, Case Report, Meta-Analysis, In Vitro)

### Changed
- **JSON is now the primary (and only) export format** -- JSON v8.0 schema with top-level keys: `paper_id`, `info`, `author`, `text`, `section`, `url`, `bib`, `xref`, `fig`, `table`, `eq`
- `bibtype` values normalized from custom capitalized strings (e.g. "Article", "BookChapter") to standard lowercase BibTeX types (e.g. "article", "incollection")
- Crossref `container-title` now routed to `booktitle` for book chapters and proceedings articles
- Demo reference tables now display "Book Title" column
- CORS origins automatically restricted from `["*"]` to `[]` in production mode (`ENVIRONMENT=production`)
- Health endpoints (`/health`, `/ready`) exempt from authentication and rate limiting
- Section classification switched from zero-shot NLI (bart-large-mnli) to lookup table + LLM fallback

### Removed
- Arrow IPC export format (v6.2 and earlier) -- replaced entirely by JSON v8.0

## [0.1.2] - 2026-02

### Added
- Evaluation harness with 9 per-field metrics (exact match, ROUGE-L, Jaccard, etc.)
- Multi-class paper type classifier (empirical, review, meta-analysis, case-study, commentary, unknown)
- OECD domain classifier using cascading zero-shot NLI (L1 + L2 taxonomy)
- Configurable reference deduplication thresholds (`DEDUP_TITLE_THRESHOLD`, `DEDUP_MIN_TITLE_LENGTH`)
- Ground truth loading from Parquet for evaluation

### Changed
- Paper type classification upgraded from binary stub to priority-ordered rule-based system
- Reference dedup thresholds now configurable via Settings (previously hardcoded)

## [0.1.1] - 2026-02

### Fixed
- OCR region label routing now uses `native_label` for correct treatment dispatch
- Markdown prefix stripping in section headers (prevents `#` leaking into classified text)
- Footnote crash on `content=None` regions
- Missing `layout_hints` attribute on OCR regions

### Added
- OCR artifact correction (ligature expansion, soft hyphen removal) at page processing level
- Reference section text preserved intact for downstream CRF/LLM segmenter
- Non-destructive IMRaD enforcement (repeatable section types preserved)
- Title fallback from first non-canonical heading when layout model and LLM both fail
- Graceful degradation on LLM failures (partial `PaperMetadata` returned instead of crash)

### Removed
- Dead AST-era code (Tier 1 citation linking, unused imports, stale type definitions)

## [0.1.0] - 2026-01

### Added
- Initial release
- PDF and DOCX input support (DOCX via LibreOffice conversion)
- OCR via glmocr SDK with Ollama, vLLM, and SGLang backends
- LLM-based metadata extraction (title, authors, DOI, keywords, references)
- Section classification using zero-shot NLI (facebook/bart-large-mnli)
- Sentence segmentation via wtpsplit (ONNX)
- Inline citation NER (DistilBERT) with citation linking
- Reference extraction (LLM and NER strategies)
- Optional Crossref reference enrichment
- Arrow IPC export (v5.5 schema) with manifest
- FastAPI REST API with Redis caching
- Gradio demo application
- CLI (`bibr-serve`, `bibr-setup`, `bibr-demo`)
- Docker deployment with GPU-accelerated OCR sidecar

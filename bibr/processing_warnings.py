"""Non-fatal processing warnings and the registry of their codes.

Every warning a run records is a :class:`ProcessingWarning`: a stable,
machine-readable ``code`` from :class:`WarningCode` and a human-readable
``message`` carrying the details (page, counts, exception type). The export
writes them to ``extraction.warnings`` as ``{code, message}`` objects.

Codes are UPPER_SNAKE, like the validation issue codes. The export schema pins
that pattern, not this list: another producer of the format may add codes of
its own, so a reader must accept a code it does not know.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum


class WarningCode(StrEnum):
    """Every code bibr writes to ``extraction.warnings[].code``.

    Each member's value is its name; :data:`DESCRIPTIONS` says what it means.
    """

    # OCR and layout parsing
    OCR_REGION_FAILED = "OCR_REGION_FAILED"
    OCR_PAGE_FAILED = "OCR_PAGE_FAILED"
    OCR_SPECIALIST_FAILED = "OCR_SPECIALIST_FAILED"
    OCR_OUTPUT_TRUNCATED = "OCR_OUTPUT_TRUNCATED"
    OCR_TABLE_INCOMPLETE = "OCR_TABLE_INCOMPLETE"
    OCR_TABLE_MALFORMED = "OCR_TABLE_MALFORMED"
    OCR_TABLE_DROPPED = "OCR_TABLE_DROPPED"
    OCR_CONTROL_CHARS = "OCR_CONTROL_CHARS"
    OCR_NATIVE_TEXT_PUA_FALLBACK = "OCR_NATIVE_TEXT_PUA_FALLBACK"
    OCR_TEXT_LAYER_FALLBACK = "OCR_TEXT_LAYER_FALLBACK"
    OCR_RECOGNIZERS_DISAGREE = "OCR_RECOGNIZERS_DISAGREE"
    # Text-layer reading (OCR backend "text-layer", or the fallback to it)
    OCR_BACKEND_UNAVAILABLE = "OCR_BACKEND_UNAVAILABLE"
    TEXT_LAYER_PAGE_UNUSABLE = "TEXT_LAYER_PAGE_UNUSABLE"
    TEXT_LAYER_REGION_UNREAD = "TEXT_LAYER_REGION_UNREAD"
    TEXT_LAYER_TABLE_REBUILT = "TEXT_LAYER_TABLE_REBUILT"
    TEXT_LAYER_FORMULA_TEXT = "TEXT_LAYER_FORMULA_TEXT"
    TEXT_LAYER_PRIVATE_USE_DROPPED = "TEXT_LAYER_PRIVATE_USE_DROPPED"
    TEXT_LAYER_GLYPHS_UNMAPPED = "TEXT_LAYER_GLYPHS_UNMAPPED"
    TEXT_LAYER_READ_ERROR = "TEXT_LAYER_READ_ERROR"
    TEXT_LAYER_OCR_LAYER_READ = "TEXT_LAYER_OCR_LAYER_READ"
    SCAN_ARTICLE_SPLIT = "SCAN_ARTICLE_SPLIT"
    NEIGHBOUR_ARTICLES_DROPPED = "NEIGHBOUR_ARTICLES_DROPPED"
    LOW_TEXT_QUALITY = "LOW_TEXT_QUALITY"
    PAGE_DPI_REDUCED = "PAGE_DPI_REDUCED"
    # Classifiers
    SECTION_CLASSIFIER_DEGRADED = "SECTION_CLASSIFIER_DEGRADED"
    SECTION_CLASSIFIER_FAILED = "SECTION_CLASSIFIER_FAILED"
    SECTION_CLASSIFIER_LLM_FAILED = "SECTION_CLASSIFIER_LLM_FAILED"
    IMPLICIT_SECTIONS_LLM_FAILED = "IMPLICIT_SECTIONS_LLM_FAILED"
    PAPER_CLASSIFIER_DEGRADED = "PAPER_CLASSIFIER_DEGRADED"
    PAPER_CLASSIFICATION_FAILED = "PAPER_CLASSIFICATION_FAILED"
    # Metadata, statements and equations
    AUTHORS_EMPTY = "AUTHORS_EMPTY"
    AUTHORS_FABRICATED = "AUTHORS_FABRICATED"
    AUTHORS_ANOMALY = "AUTHORS_ANOMALY"
    AUTHORS_LLM_FAILED = "AUTHORS_LLM_FAILED"
    AUTHORS_TRUNCATED = "AUTHORS_TRUNCATED"
    AUTHORS_PARTIAL = "AUTHORS_PARTIAL"
    LLM_RESPONSE_REPAIRED = "LLM_RESPONSE_REPAIRED"
    LLM_SKIPPED = "LLM_SKIPPED"
    FRONT_TAGGER_UNAVAILABLE = "FRONT_TAGGER_UNAVAILABLE"
    FRONT_TAGGER_FLAGGED = "FRONT_TAGGER_FLAGGED"
    FRONT_MATTER_NOT_READ = "FRONT_MATTER_NOT_READ"
    SELF_CITATION_FILLED = "SELF_CITATION_FILLED"
    PUBLICATION_DATE_COMPLETED = "PUBLICATION_DATE_COMPLETED"
    STATEMENT_LEXICAL_FALLBACK = "STATEMENT_LEXICAL_FALLBACK"
    STATEMENT_TAGGER = "STATEMENT_TAGGER"
    RESEARCH_INTEGRITY_LLM_FAILED = "RESEARCH_INTEGRITY_LLM_FAILED"
    EQUATION_LLM_FALLBACK_TIMEOUT = "EQUATION_LLM_FALLBACK_TIMEOUT"
    EQUATION_LLM_FALLBACK_FAILED = "EQUATION_LLM_FALLBACK_FAILED"
    CITATION_LLM_FAILED = "CITATION_LLM_FAILED"
    # Reference section
    REF_SECTION_NOT_FOUND = "REF_SECTION_NOT_FOUND"
    REF_SECTION_INFERRED = "REF_SECTION_INFERRED"
    REF_FOOTNOTE_CITATIONS = "REF_FOOTNOTE_CITATIONS"
    # Reference segmentation
    REF_SEG_GEOM_CASCADE = "REF_SEG_GEOM_CASCADE"
    REF_SEG_REGION_CASCADE = "REF_SEG_REGION_CASCADE"
    REF_SEG_REGION_ERROR = "REF_SEG_REGION_ERROR"
    REF_SEG_REGION_RECOVERY = "REF_SEG_REGION_RECOVERY"
    REF_SEG_CRF_FALLBACK = "REF_SEG_CRF_FALLBACK"
    REF_SEG_CRF_ERROR = "REF_SEG_CRF_ERROR"
    REF_SEG_MARKER_SPLIT_RECOVERY = "REF_SEG_MARKER_SPLIT_RECOVERY"
    REF_SEG_FAILED = "REF_SEG_FAILED"
    REF_SEG_NOT_SPLIT = "REF_SEG_NOT_SPLIT"
    REF_SEG_MERGE_SPLIT = "REF_SEG_MERGE_SPLIT"
    # Reference parsing
    REF_PARSE_NER_FALLBACK = "REF_PARSE_NER_FALLBACK"
    REF_PARSE_LOST = "REF_PARSE_LOST"
    REF_PARSE_SALVAGE_RECOVERY = "REF_PARSE_SALVAGE_RECOVERY"
    REF_PARSE_SPLIT_RECOVERY = "REF_PARSE_SPLIT_RECOVERY"
    REF_PARSE_TRUNCATED = "REF_PARSE_TRUNCATED"
    REF_PARSE_FINALIZE_FAILED = "REF_PARSE_FINALIZE_FAILED"
    REF_EXTRACTION_ERROR = "REF_EXTRACTION_ERROR"
    REF_UNDER_EXTRACTION_SUSPECTED = "REF_UNDER_EXTRACTION_SUSPECTED"
    # Enrichment
    CROSSREF_ENRICHMENT_TIMEOUT = "CROSSREF_ENRICHMENT_TIMEOUT"
    CROSSREF_ENRICHMENT_FAILED = "CROSSREF_ENRICHMENT_FAILED"
    ENRICHMENT_LOOKUP_FAILED = "ENRICHMENT_LOOKUP_FAILED"
    RESOLVER_FALLBACK_TIMEOUT = "RESOLVER_FALLBACK_TIMEOUT"
    RESOLVER_FALLBACK_FAILED = "RESOLVER_FALLBACK_FAILED"
    ROR_MATCHING_TIMEOUT = "ROR_MATCHING_TIMEOUT"
    ROR_MATCHING_FAILED = "ROR_MATCHING_FAILED"
    ENRICHER_FAILED = "ENRICHER_FAILED"
    ENRICHMENT_INCOMPLETE = "ENRICHMENT_INCOMPLETE"
    CONSOLIDATE_WITHOUT_ENRICHMENT = "CONSOLIDATE_WITHOUT_ENRICHMENT"
    # Export content
    URL_MALFORMED_DROPPED = "URL_MALFORMED_DROPPED"
    EPUB_SPINE_MEMBER_SKIPPED = "EPUB_SPINE_MEMBER_SKIPPED"
    DOCX_TABLE_DROPPED = "DOCX_TABLE_DROPPED"
    DOCX_FIGURES_DROPPED = "DOCX_FIGURES_DROPPED"
    DOCX_FIGURE_IMAGES_OMITTED = "DOCX_FIGURE_IMAGES_OMITTED"
    TABLE_CONTENTS_OMITTED = "TABLE_CONTENTS_OMITTED"
    # JATS + PDF multimodal fusion
    JATS_PDF_FUSION_FAILED = "JATS_PDF_FUSION_FAILED"
    JATS_PDF_MISMATCH = "JATS_PDF_MISMATCH"
    JATS_PDF_LOW_ALIGNMENT = "JATS_PDF_LOW_ALIGNMENT"
    JATS_PDF_DISCREPANCY = "JATS_PDF_DISCREPANCY"
    JATS_PDF_TABLE_RECOVERED = "JATS_PDF_TABLE_RECOVERED"
    JATS_PDF_TABLE_IMAGE_ONLY = "JATS_PDF_TABLE_IMAGE_ONLY"
    # Model overrides
    MODEL_OVERRIDE_INFERENCE_FAILED = "MODEL_OVERRIDE_INFERENCE_FAILED"


DESCRIPTIONS: dict[WarningCode, str] = {
    WarningCode.OCR_REGION_FAILED: "OCR of a layout region failed; its text is missing.",
    WarningCode.OCR_PAGE_FAILED: "OCR of a whole page failed; its text is missing.",
    WarningCode.OCR_SPECIALIST_FAILED: "A formula or table specialist could not finish. "
    "Affected regions retain their text-layer reading, which may be empty.",
    WarningCode.OCR_OUTPUT_TRUNCATED: "OCR output for a region stopped at the generation "
    "limit; its text may be cut off.",
    WarningCode.OCR_TABLE_INCOMPLETE: "OCR output for a table stopped early or is not a closed "
    "grid; the table may be incomplete.",
    WarningCode.OCR_TABLE_MALFORMED: "The spans of an OCR table could not be resolved; the "
    "table was kept without merged cells.",
    WarningCode.OCR_TABLE_DROPPED: "Regions that look like tables could not be read as one and "
    "were left out; the message quotes them, since some are no tables, such as a running head.",
    WarningCode.OCR_CONTROL_CHARS: "OCR output contained control characters; section headers "
    "and references may be unreliable.",
    WarningCode.OCR_NATIVE_TEXT_PUA_FALLBACK: "Embedded PDF text used private-use characters; "
    "those regions were read with OCR instead.",
    WarningCode.OCR_TEXT_LAYER_FALLBACK: "OCR returned no text for regions of a scanned page "
    "(blank answers or failed requests); they were read from the page's invisible text layer "
    "instead.",
    WarningCode.OCR_RECOGNIZERS_DISAGREE: "On scanned pages, a second OCR recognizer read some "
    "regions differently; the regions that disagreed most were escalated or flagged "
    "(regions[]._ocr_consensus).",
    WarningCode.OCR_BACKEND_UNAVAILABLE: "No OCR backend can start on this machine, so the PDF "
    "was read from its embedded text layer alone (OCR_FALLBACK_TO_TEXT_LAYER=auto); scanned "
    "pages are missing.",
    WarningCode.TEXT_LAYER_PAGE_UNUSABLE: "A page has no usable text layer (a scan, or text "
    "that is missing, corrupt or misplaced); with no OCR its text regions are empty.",
    WarningCode.TEXT_LAYER_REGION_UNREAD: "Layout regions had no text in the PDF text layer "
    "(text drawn as an image or as vector paths) and, with no OCR, are empty.",
    WarningCode.TEXT_LAYER_TABLE_REBUILT: "Tables were rebuilt from the positions of the words "
    "on the page, not read by a table model; merged cells and multi-line cells may be split.",
    WarningCode.TEXT_LAYER_FORMULA_TEXT: "Display formulas were read from the PDF text layer as "
    "plain text, not LaTeX; their formatted text may lose sub- and superscripts.",
    WarningCode.TEXT_LAYER_PRIVATE_USE_DROPPED: "Private-use code points (publisher icons or "
    "unmapped glyphs) were dropped from the PDF text layer; a letter drawn that way inside a "
    "word is missing from it.",
    WarningCode.TEXT_LAYER_GLYPHS_UNMAPPED: "Glyphs with no character mapping in the PDF text "
    "layer are shown as U+FFFD; a letter or a symbol such as a minus or degree sign is missing "
    "there.",
    WarningCode.TEXT_LAYER_READ_ERROR: "bibr failed while reading layout regions from the PDF "
    "text layer (a fault in bibr, not in the PDF); those regions are empty. Please report it.",
    WarningCode.TEXT_LAYER_OCR_LAYER_READ: "Scanned pages were read from the OCR text layer the "
    "PDF carries (OCR_TEXT_LAYER_READ_OCR_LAYER, or in place of refusing the file as a "
    "scan), not by an OCR model; that layer is the "
    "scanner's or publisher's reading and is often less accurate than OCR.",
    WarningCode.SCAN_ARTICLE_SPLIT: "Regions of neighbouring articles on scanned pages (the "
    "previous article's tail, the next article's start, floats above the title) were dropped "
    "before parsing.",
    WarningCode.NEIGHBOUR_ARTICLES_DROPPED: "The PDF also prints the end of the article before "
    "or the start of the next one (or a filler of the journal), as journals do that cut it from "
    "whole pages of an issue; those regions were dropped before parsing.",
    WarningCode.LOW_TEXT_QUALITY: "The text-quality score is below the warning threshold.",
    WarningCode.PAGE_DPI_REDUCED: "A page too large for the render budget at the configured "
    "DPI was rendered at a lower DPI for layout and OCR.",
    WarningCode.SECTION_CLASSIFIER_DEGRADED: "The trained section classifier did not answer; "
    "the LLM classified the section headers.",
    WarningCode.SECTION_CLASSIFIER_FAILED: "A standard run's trained section classifier did not "
    "answer (it failed to load or to classify), and standard mode has no LLM tier to take over; "
    "the headers the alias table does not settle keep their alias prior or stay unknown.",
    WarningCode.SECTION_CLASSIFIER_LLM_FAILED: "The LLM section classification call failed; "
    "the headers it was asked about keep an alias prior or stay unknown.",
    WarningCode.IMPLICIT_SECTIONS_LLM_FAILED: "The LLM front-matter section detection call "
    "failed; the positional page-1 heuristic placed the abstract.",
    WarningCode.PAPER_CLASSIFIER_DEGRADED: "The trained paper classifier did not answer; the "
    "LLM classified the paper.",
    WarningCode.PAPER_CLASSIFICATION_FAILED: "Paper classification failed; paper_type and the "
    "OECD fields are empty.",
    WarningCode.AUTHORS_EMPTY: "No authors were extracted from a paper that is not a "
    "correction notice.",
    WarningCode.AUTHORS_FABRICATED: "Extracted authors were discarded because none appears in "
    "the text the extraction was given.",
    WarningCode.AUTHORS_ANOMALY: "The extracted author list looked degenerate and was trimmed "
    "or emptied.",
    WarningCode.AUTHORS_LLM_FAILED: "The author LLM call failed; the authors come from the "
    "empty-author recovery or a fallback, or are empty.",
    WarningCode.AUTHORS_TRUNCATED: "The author response stopped at the output-token limit; its "
    "complete leading authors were kept, and the list may be incomplete.",
    WarningCode.AUTHORS_PARTIAL: "The author response failed validation; the leading authors "
    "that validated were kept, and the list may be incomplete.",
    WarningCode.LLM_RESPONSE_REPAIRED: "A finished core-metadata LLM response failed validation "
    "and was repaired locally (invalid backslash escapes, or prose around its JSON); the "
    "repaired response passed the same validation.",
    WarningCode.LLM_SKIPPED: "Legacy warning code from earlier fast/lite exports noting that no "
    "LLM call was made; standard mode no longer emits it (extraction.settings.mode records the "
    "mode). Kept for backwards compatibility with older exports; it is not a failure and an "
    "export carrying it is final.",
    WarningCode.FRONT_TAGGER_UNAVAILABLE: "A standard run could not read the front matter: the "
    "front-matter tagger's model was missing, failed to load or failed on this paper, so the "
    "title, authors and abstract are empty or come from fallbacks.",
    WarningCode.FRONT_TAGGER_FLAGGED: "A standard run took the front-matter tagger's answer "
    "although it reported problems with it (the message lists them); the title, authors or "
    "abstract may be incomplete.",
    WarningCode.FRONT_MATTER_NOT_READ: "A standard run had no page for the front-matter tagger to "
    "read (exports of Word files by earlier versions carry this): the title and abstract come "
    "from the document's headings and sections where it has them, and the authors were not read.",
    WarningCode.SELF_CITATION_FILLED: "The extraction found no title or no authors, and they "
    "were read from the citation the paper prints on its first page ('To cite this article: "
    "...', SELF_CITATION_METADATA); the message names the fields and the text rows.",
    WarningCode.PUBLICATION_DATE_COMPLETED: "The publication date had no day or no month, and "
    "the title page prints the full date after its label; the message gives both.",
    WarningCode.STATEMENT_LEXICAL_FALLBACK: "A research-integrity statement was found by its "
    "wording in the running text, not under a heading of its own; the message names the field.",
    WarningCode.STATEMENT_TAGGER: "A funding, competing interests, ethics or data "
    "availability statement, or an acknowledgments or author contributions section the "
    "paper had none of, was taken from the opt-in statement tagger "
    "(ML_STATEMENT_TAGGER_MODEL_ID); the message names it.",
    WarningCode.RESEARCH_INTEGRITY_LLM_FAILED: "The research-integrity LLM call failed; "
    "structured funding, author roles and parsed affiliation parts are missing.",
    WarningCode.EQUATION_LLM_FALLBACK_TIMEOUT: "The equation LLM fallback timed out; only "
    "regex-extracted equations are kept.",
    WarningCode.EQUATION_LLM_FALLBACK_FAILED: "The equation LLM fallback failed for some or all "
    "batches; their candidate sentences keep only regex-extracted equations.",
    WarningCode.CITATION_LLM_FAILED: "The LLM citation-resolution call failed; the ambiguous "
    "in-text citations it was asked about stay unlinked.",
    WarningCode.REF_SECTION_NOT_FOUND: "No reference section was found; the reference list is "
    "empty unless the references were read from the notes (REF_FOOTNOTE_CITATIONS).",
    WarningCode.REF_SECTION_INFERRED: "No heading was classified as the reference section; "
    "layout found reference regions, so the last unclassified section was taken as the "
    "reference list.",
    WarningCode.REF_FOOTNOTE_CITATIONS: "No reference list was located, or the one located "
    "yielded at most two references; the references were read from the citations in the "
    "paper's footnotes and endnotes, one per cited work. The paper may still print a list the "
    "locator missed.",
    WarningCode.REF_SEG_GEOM_CASCADE: "Geometry reference segmentation declined; the next tier "
    "segmented the references.",
    WarningCode.REF_SEG_REGION_CASCADE: "Region-anchor reference segmentation declined or found "
    "too few references; the next tier segmented them.",
    WarningCode.REF_SEG_REGION_ERROR: "Region-anchor reference segmentation raised an error.",
    WarningCode.REF_SEG_REGION_RECOVERY: "References were segmented from layout regions after "
    "another tier declined.",
    WarningCode.REF_SEG_CRF_FALLBACK: "LLM reference segmentation failed, is disabled, or is not "
    "part of a standard run; segmentation fell back to layout regions or the CRF.",
    WarningCode.REF_SEG_CRF_ERROR: "The CRF reference segmenter raised an error.",
    WarningCode.REF_SEG_MARKER_SPLIT_RECOVERY: "Every segmenter failed; the references were "
    "split on their printed markers.",
    WarningCode.REF_SEG_FAILED: "A non-empty reference section produced no references.",
    WarningCode.REF_SEG_NOT_SPLIT: "The text reference segmenter found no reference start in "
    "a reference list found by its heading, so the list could not be split into entries; it is "
    "exported as one block (the merged-reference splitter may still cut it).",
    WarningCode.REF_SEG_MERGE_SPLIT: "Reference strings holding several references were split.",
    WarningCode.REF_PARSE_NER_FALLBACK: "LLM reference parsing failed or skipped entries; the "
    "local NER parser parsed them.",
    WarningCode.REF_PARSE_LOST: "Reference parsing failed or produced unusable entries that "
    "could not be recovered.",
    WarningCode.REF_PARSE_SALVAGE_RECOVERY: "Complete references were salvaged from a truncated "
    "LLM completion.",
    WarningCode.REF_PARSE_SPLIT_RECOVERY: "References were re-parsed in smaller LLM batches "
    "after a batch failed.",
    WarningCode.REF_PARSE_TRUNCATED: "References longer than the NER parser's input window were "
    "parsed from their start only; fields after it (often pages, DOI or URL) may be missing.",
    WarningCode.REF_PARSE_FINALIZE_FAILED: "Cleaning up a parsed reference's fields (page "
    "range, DOI, Vancouver tail) raised an error; that reference keeps its fields as parsed.",
    WarningCode.REF_EXTRACTION_ERROR: "Reference extraction raised an unexpected error; the "
    "references are missing.",
    WarningCode.REF_UNDER_EXTRACTION_SUSPECTED: "Far fewer references were parsed than the body "
    "cites; reference entries may have been dropped.",
    WarningCode.CROSSREF_ENRICHMENT_TIMEOUT: "Crossref enrichment stopped at its per-paper time "
    "budget.",
    WarningCode.CROSSREF_ENRICHMENT_FAILED: "Crossref enrichment failed.",
    WarningCode.ENRICHMENT_LOOKUP_FAILED: "A registry lookup for a reference or the paper's DOI "
    "failed.",
    WarningCode.RESOLVER_FALLBACK_TIMEOUT: "The resolver fallback stopped at its time budget.",
    WarningCode.RESOLVER_FALLBACK_FAILED: "The resolver fallback failed.",
    WarningCode.ROR_MATCHING_TIMEOUT: "ROR matching stopped at its time budget; some "
    "affiliation and funder strings are unmatched.",
    WarningCode.ROR_MATCHING_FAILED: "ROR lookups failed (an HTTP error, a transport failure, "
    "the pause after ROR answered 429 or 403, or bibr's own ROR request budget spent until after "
    "the paper's ROR time budget); those affiliation and funder strings are unmatched.",
    WarningCode.ENRICHER_FAILED: "An enricher raised an unexpected error.",
    WarningCode.ENRICHMENT_INCOMPLETE: "Enrichment ended incomplete; the message is the reason "
    "recorded with the checkpoint.",
    WarningCode.CONSOLIDATE_WITHOUT_ENRICHMENT: "Consolidation was requested but enrichment is "
    "off, so there were no matches to merge.",
    WarningCode.URL_MALFORMED_DROPPED: "A link was dropped from the export as malformed; "
    "the URL is lost from the payload.",
    WarningCode.EPUB_SPINE_MEMBER_SKIPPED: "An ePub spine member was missing from the "
    "archive; its text is absent from the export.",
    WarningCode.DOCX_TABLE_DROPPED: "A DOCX table had more grid cells than the per-table "
    "limit, or took the document past its limit on grid cells or cell text (a merged cell "
    "counts once per grid cell it covers), and was dropped.",
    WarningCode.DOCX_FIGURES_DROPPED: "A DOCX had more pictures than the figure limit; the "
    "pictures past it were dropped.",
    WarningCode.DOCX_FIGURE_IMAGES_OMITTED: "The images of a DOCX's figures passed the image "
    "data limit (an image counts once per figure showing it); the figures past it are kept "
    "without an image.",
    WarningCode.TABLE_CONTENTS_OMITTED: "An HTML, ePub or JATS table expanded far past its "
    "markup, or its size as rendered (escaped text and cell markup in every cell, a spanned "
    "cell's text once per cell it covers) or its cells passed the table limits; it is kept "
    "without contents when its caption labels it (JATS: when it has a label or caption) and "
    "dropped otherwise.",
    WarningCode.JATS_PDF_FUSION_FAILED: "The companion PDF supplied for JATS+PDF fusion could "
    "not be read or aligned; the JATS extraction was kept without PDF grounding.",
    WarningCode.JATS_PDF_MISMATCH: "The companion PDF's DOI or title does not match the JATS "
    "XML; PDF grounding and float recovery were skipped to avoid mixing documents.",
    WarningCode.JATS_PDF_LOW_ALIGNMENT: "Fewer than half of the JATS body sentences matched "
    "the companion PDF's text layer (for example, a preprint paired with a revised publisher "
    "XML, or a scanned PDF).",
    WarningCode.JATS_PDF_DISCREPANCY: "A factual or statistical value (DOI, title, or reported "
    "statistic) in the JATS XML disagreed with the grounded text in the companion PDF.",
    WarningCode.JATS_PDF_TABLE_RECOVERED: "An image-only or empty JATS table was rebuilt from "
    "the companion PDF's embedded text layer.",
    WarningCode.JATS_PDF_TABLE_IMAGE_ONLY: "An image-only JATS table was located on the "
    "companion PDF page, but the PDF had no text-layer glyphs inside the table region to "
    "rebuild cells from.",
    WarningCode.MODEL_OVERRIDE_INFERENCE_FAILED: "A model set away from its shipped default "
    "(a model override) loaded but raised on this paper; the paper took that tier's error "
    "path, which is not always what a run without the override would do, so this export does "
    "not show the candidate's answer. The run stops after the override raised on several "
    "papers in a row on which it ran.",
}


# Codes that say that content of the paper may be missing from the result, and which.
# ``bibr chew`` and ``bibr inspect`` say so, as the checks of the validation see only
# what is there. A code that ordinary papers carry (a logo in a page header is a region
# without text) does not belong here. Decide for each new code.
INCOMPLETE_PARTS: dict[str, str] = {
    WarningCode.OCR_REGION_FAILED: "text",
    WarningCode.OCR_PAGE_FAILED: "text",
    WarningCode.OCR_OUTPUT_TRUNCATED: "text",
    WarningCode.OCR_BACKEND_UNAVAILABLE: "text",
    WarningCode.TEXT_LAYER_PAGE_UNUSABLE: "text",
    WarningCode.TEXT_LAYER_READ_ERROR: "text",
    WarningCode.EPUB_SPINE_MEMBER_SKIPPED: "text",
    WarningCode.OCR_TABLE_INCOMPLETE: "tables",
    WarningCode.OCR_TABLE_DROPPED: "tables",
    WarningCode.DOCX_TABLE_DROPPED: "tables",
    WarningCode.TABLE_CONTENTS_OMITTED: "tables",
    WarningCode.DOCX_FIGURES_DROPPED: "figures",
    WarningCode.FRONT_TAGGER_UNAVAILABLE: "title and authors",
    WarningCode.FRONT_MATTER_NOT_READ: "title and authors",
    WarningCode.AUTHORS_EMPTY: "authors",
    WarningCode.AUTHORS_FABRICATED: "authors",
    WarningCode.AUTHORS_LLM_FAILED: "authors",
    WarningCode.AUTHORS_TRUNCATED: "authors",
    WarningCode.AUTHORS_PARTIAL: "authors",
    WarningCode.REF_SECTION_NOT_FOUND: "references",
    WarningCode.REF_SEG_FAILED: "references",
    WarningCode.REF_PARSE_LOST: "references",
    WarningCode.REF_EXTRACTION_ERROR: "references",
    WarningCode.REF_UNDER_EXTRACTION_SUSPECTED: "references",
}


# Codes that record a failure a later run of the same input may not repeat: a
# timeout, an outage, or a call that failed. An export carrying one is not a
# final answer, so serve does not cache it. Decide for each new code whether
# it belongs here.
NOT_FINAL_CODES: frozenset[WarningCode] = frozenset(
    {
        WarningCode.OCR_REGION_FAILED,
        WarningCode.OCR_PAGE_FAILED,
        WarningCode.OCR_SPECIALIST_FAILED,
        WarningCode.OCR_TEXT_LAYER_FALLBACK,
        WarningCode.SECTION_CLASSIFIER_FAILED,
        # An OCR engine that could not start may start next time. The other
        # TEXT_LAYER_* codes are final: the same text layer gives the same
        # empty regions on every run of the text-layer backend.
        WarningCode.OCR_BACKEND_UNAVAILABLE,
        WarningCode.SECTION_CLASSIFIER_LLM_FAILED,
        WarningCode.IMPLICIT_SECTIONS_LLM_FAILED,
        WarningCode.PAPER_CLASSIFICATION_FAILED,
        WarningCode.AUTHORS_LLM_FAILED,
        WarningCode.FRONT_TAGGER_UNAVAILABLE,
        WarningCode.RESEARCH_INTEGRITY_LLM_FAILED,
        WarningCode.EQUATION_LLM_FALLBACK_TIMEOUT,
        WarningCode.EQUATION_LLM_FALLBACK_FAILED,
        WarningCode.CITATION_LLM_FAILED,
        WarningCode.REF_EXTRACTION_ERROR,
        WarningCode.CROSSREF_ENRICHMENT_TIMEOUT,
        WarningCode.CROSSREF_ENRICHMENT_FAILED,
        WarningCode.ENRICHMENT_LOOKUP_FAILED,
        WarningCode.RESOLVER_FALLBACK_TIMEOUT,
        WarningCode.RESOLVER_FALLBACK_FAILED,
        WarningCode.ROR_MATCHING_TIMEOUT,
        WarningCode.ROR_MATCHING_FAILED,
        WarningCode.ENRICHER_FAILED,
        WarningCode.ENRICHMENT_INCOMPLETE,
        WarningCode.MODEL_OVERRIDE_INFERENCE_FAILED,
    }
)


@dataclass(frozen=True)
class ProcessingWarning:
    """One non-fatal processing warning: a stable code and a readable message.

    Frozen and hashable, so the pipeline de-duplicates warnings with
    ``dict.fromkeys`` wherever it merges them.
    """

    code: str
    message: str

    def __post_init__(self) -> None:
        # Store a WarningCode member as the plain string it equals.
        object.__setattr__(self, "code", str(self.code))

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}

    @classmethod
    def from_dict(cls, value: object) -> ProcessingWarning:
        """Decode an exported ``{code, message}`` object; a warning passes through.

        Raises ``ValueError`` for anything else, such as an older export's prose string.
        """
        if isinstance(value, ProcessingWarning):
            return value
        if (
            not isinstance(value, Mapping)
            or set(value) != {"code", "message"}
            or not isinstance(value["code"], str)
            or not isinstance(value["message"], str)
        ):
            raise ValueError(f"not a {{code, message}} processing warning: {value!r:.80}")
        return cls(value["code"], value["message"])

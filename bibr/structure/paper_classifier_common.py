"""Torch-free pieces shared by the paper classifier's runtimes.

Supports both input templates:
- ``title_abstract_v1`` (legacy bundles): cleaned title and abstract joined by
  ``" [SEP] "``, dropping either part when empty.
- ``doc_context_v2`` (v2 multilingual hierarchical bundles): structured priority-ordered
  document context (title, page-1 article-type banner, journal, keywords, bucketed
  structural stats, section headings, abstract, and opening body excerpt when abstract
  is absent/short). Empty fields are omitted cleanly so bare ``(title, abstract)``
  callers still work.

Also provides the shared hierarchical L1->L2 decoding helper and the deterministic
``PaperContents`` -> :class:`PaperClassificationInput` extractor.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

if TYPE_CHECKING:
    from typing import TypedDict

    from bibr.config import GlobalSettings
    from bibr.extract.front_matter import FrontMatterResolution
    from bibr.paper_contents import PaperContents
    from bibr.pipeline.classifier_resources import ClassifierResources
    from bibr.structure.paper_classifier_model import PaperClassifierModel
    from bibr.structure.paper_classifier_onnx import OnnxPaperClassifierModel

    PaperClassifier: TypeAlias = PaperClassifierModel | OnnxPaperClassifierModel

logger = logging.getLogger(__name__)

# Byte-identical to bibr-training's dataset.TEXT_SEPARATOR (line 18).
_TEXT_SEPARATOR = " [SEP] "
# The marker inside _TEXT_SEPARATOR: the tokenizer has to give it back as a
# single id for title_abstract_v1 bundles (see utils.onnx_tokenizer.require_added_token).
TEMPLATE_SEPARATOR = _TEXT_SEPARATOR.strip()
# Byte-identical to bibr-training's dataset._clean_str whitespace normalization.
_WS_RE = re.compile(r"\s+")

# Cap per forward pass — same MPS-correctness rationale as the section model.
_MAX_INFERENCE_BATCH = 64

INPUT_TEMPLATE_V1 = "title_abstract_v1"
INPUT_TEMPLATE_V2 = "doc_context_v2"

# High-precision multilingual article-type rubric pattern (page-1 publisher banners).
_ARTICLE_BANNER_RE = re.compile(
    r"^(?:"
    r"(?:original\s+(?:research(?:\s+article)?|article|paper|investigation|study|contribution))"
    r"|(?:research\s+(?:article|paper|note|letter|report|brief|communication))"
    r"|(?:full[- ]length\s+article|regular\s+(?:article|paper)|feature\s+article)"
    r"|(?:brief\s+(?:report|communication|research\s+report)|short\s+(?:communication|report|paper|note)|rapid\s+communication|preliminary\s+report|technical\s+(?:note|report))"
    r"|(?:data\s+(?:paper|descriptor|article|note)|methods?\s+(?:article|paper)|methodology\s+(?:article|paper)|study\s+protocol|registered\s+report|clinical\s+trial)"
    r"|(?:(?:systematic|scoping|narrative|literature|critical|integrative|mini[- ]?|umbrella|rapid|state[- ]of[- ]the[- ]art|invited|topical)?\s*review(?:\s+article|\s+paper)?(?:\s+and\s+meta[- ]?analysis)?)"
    r"|(?:survey(?:\s+paper|\s+article)?|overview|tutorial)"
    r"|(?:(?:network\s+)?meta[- ]?analysis)"
    r"|(?:case\s+(?:report|study|studies|series|presentation|note|conference|in\s+point)|clinical\s+case(?:\s+report)?)"
    r"|(?:commentary|comment|invited\s+commentary|editorial|guest\s+editorial|letter(?:\s+to\s+the\s+editors?)?|letters?\s+to\s+the\s+editors?|correspondence|perspective|perspectives|viewpoint|opinion|debate|forum|essay|reply|response|rejoinder|author['’]?s?\s+reply|book\s+review|news\s+and\s+views|spotlight|focus|highlight|research\s+highlight|point\s+of\s+view|special\s+report|policy\s+forum|discussion\s+paper)"
    r"|(?:corrigendum|correction|author\s+correction|publisher\s+correction|erratum|errata|retraction(?:\s+note|\s+notice)?|withdrawal|expression\s+of\s+concern)"
    r"|(?:art[ií]culo\s+original|art[ií]culo\s+de\s+revisi[oó]n|revisi[oó]n(?:\s+sistem[aá]tica)?|estudio\s+de\s+caso|caso\s+cl[ií]nico|carta\s+al\s+editor|fe\s+de\s+erratas|correcci[oó]n|retractaci[oó]n)"
    r"|(?:artigo\s+original|artigo\s+de\s+revis[aã]o|revis[aã]o(?:\s+sistem[aá]tica)?|relato\s+de\s+caso|estudo\s+de\s+caso|carta\s+aos?\s+editor(?:es)?|retrata[cç][aã]o)"
    r"|(?:originalarbeit|originalbeitrag|übersichtsarbeit|übersicht|fallbericht|kasuistik|kommentar|leserbrief|kurzmitteilung|korrektur|berichtigung)"
    r"|(?:article\s+original|revue(?:\s+de\s+la\s+litt[eé]rature|\s+g[eé]n[eé]rale)?|mise\s+au\s+point|cas\s+clinique|[eé]tude\s+de\s+cas|lettre\s+[aà]\s+l['’][eé]diteur|[eé]ditorial|rectificatif)"
    r"|(?:articolo\s+originale|rassegna|caso\s+clinico|lettera\s+all['’]editore)"
    r"|(?:оригинальная\s+статья|оригинальное\s+исследование|обзор(?:\s+литературы)?|клинический\s+случай|письмо\s+в\s+редакцию|редакционная\s+статья|комментарий|исправление|отзыв\s+статьи)"
    r"|(?:论著|原创研究|综述|系统评价|病例报告|述评|专家述评|评论|读者来信|勘误|更正|撤稿)"
    r"|(?:原著|原著論文|総説|症例報告|短報|訂正|撤回)"
    r")$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PaperClassificationInput:
    """Rich document-aware input for the paper classifier (``doc_context_v2``)."""

    title: str = ""
    abstract: str = ""
    banner: str = ""
    journal: str = ""
    keywords: str = ""
    stats: str = ""
    headings: str = ""
    excerpt: str = ""


PaperClassifierItem = tuple[str, str] | PaperClassificationInput

if TYPE_CHECKING:

    class PaperClassifierOptions(TypedDict, total=False):
        """Optional arguments shared by callers of classify_paper_async."""

        classifier_resources: ClassifierResources | None
        settings: GlobalSettings
        paper_input: PaperClassificationInput


@dataclass
class PaperClassificationPrediction:
    """One paper's multitask prediction with per-head calibrated softmax confidences."""

    oecd_l1: str
    oecd_l1_score: float
    oecd_l2: str
    oecd_l2_score: float
    paper_type: str
    paper_type_score: float


def _clean_str(value: str | None) -> str:
    """Whitespace-collapse + strip, matching bibr-training's _clean_str."""
    if value is None:
        return ""
    return _WS_RE.sub(" ", str(value)).strip()


def _build_input_text(title: str | None, abstract: str | None) -> str:
    """Build the title_abstract_v1 input text, byte-identical to training.

    ``" [SEP] ".join(non-empty cleaned parts)`` — dropping the separator when
    either title or abstract is empty.
    """
    parts = [p for p in (_clean_str(title), _clean_str(abstract)) if p]
    return _TEXT_SEPARATOR.join(parts)


def normalize_article_banner(text: str | None) -> str:
    """Return a clean rubric string if *text* matches an article-type banner, else ''."""
    cleaned = _clean_str(text)
    if not cleaned or len(cleaned) > 80:
        return ""
    stripped = re.sub(r"^[\s•▪■●◆▶►|:/\-–—]+|[\s•▪■●◆▶►|:/\-–—]+$", "", cleaned)
    stripped = unicodedata.normalize("NFKC", stripped)
    if not stripped or len(stripped) > 65:
        return ""
    for part in re.split(r"\s*[|•·]\s*", stripped):
        part = re.sub(r"^(?:article\s+)?type\s*:\s*", "", part, flags=re.IGNORECASE).strip()
        if _ARTICLE_BANNER_RE.match(part):
            return part
    return ""


def _bucket_pages(n_pages: int | None) -> str:
    if not n_pages or n_pages <= 0:
        return ""
    if n_pages == 1:
        return "1"
    if n_pages <= 3:
        return "2-3"
    if n_pages <= 7:
        return "4-7"
    if n_pages <= 15:
        return "8-15"
    return "16+"


def _bucket_words(n_words: int | None) -> str:
    if n_words is None or n_words < 0:
        return ""
    if n_words < 500:
        return "<500"
    if n_words < 1500:
        return "500-1500"
    if n_words < 4000:
        return "1500-4000"
    if n_words < 8000:
        return "4000-8000"
    return "8000+"


def _bucket_refs(n_refs: int | None) -> str:
    if n_refs is None or n_refs < 0:
        return ""
    if n_refs == 0:
        return "0"
    if n_refs <= 5:
        return "1-5"
    if n_refs <= 15:
        return "6-15"
    if n_refs <= 40:
        return "16-40"
    return "41+"


def _bucket_visuals(n_visuals: int | None) -> str:
    if n_visuals is None or n_visuals < 0:
        return ""
    if n_visuals == 0:
        return "0"
    if n_visuals <= 2:
        return "1-2"
    if n_visuals <= 6:
        return "3-6"
    return "7+"


def format_doc_stats(
    *,
    n_pages: int | None = None,
    n_words: int | None = None,
    n_refs: int | None = None,
    n_visuals: int | None = None,
    has_abstract: bool | None = None,
) -> str:
    """Format compact, parser-noise-invariant bucketed document stats."""
    parts: list[str] = []
    if p := _bucket_pages(n_pages):
        parts.append(f"pages={p}")
    if w := _bucket_words(n_words):
        parts.append(f"words={w}")
    if r := _bucket_refs(n_refs):
        parts.append(f"refs={r}")
    if v := _bucket_visuals(n_visuals):
        parts.append(f"visuals={v}")
    if has_abstract is not None:
        parts.append(f"abstract={'yes' if has_abstract else 'no'}")
    return "; ".join(parts)


def build_doc_context_v2(inp: PaperClassificationInput) -> str:
    """Build the ``doc_context_v2`` input text, byte-identical to training.

    Priority-orders short, high-signal fields first so truncation at ``max_length``
    only trims the tail of a long abstract or body excerpt.
    """
    title = _clean_str(inp.title)[:500]
    banner = _clean_str(inp.banner)[:100]
    journal = _clean_str(inp.journal)[:160]
    keywords = _clean_str(inp.keywords)[:240]
    stats = _clean_str(inp.stats)[:160]
    headings = _clean_str(inp.headings)[:350]
    abstract = _clean_str(inp.abstract)[:3000]
    excerpt = _clean_str(inp.excerpt)[:1000] if len(abstract) < 120 else ""

    lines: list[str] = []
    if title:
        lines.append(f"Title: {title}")
    if banner:
        lines.append(f"Banner: {banner}")
    if journal:
        lines.append(f"Journal: {journal}")
    if keywords:
        lines.append(f"Keywords: {keywords}")
    if stats:
        lines.append(f"Structure: {stats}")
    if headings:
        lines.append(f"Headings: {headings}")
    if abstract:
        lines.append(f"Abstract: {abstract}")
    if excerpt:
        lines.append(f"Excerpt: {excerpt}")
    return "\n".join(lines)


def format_classifier_item(
    item: PaperClassifierItem,
    input_template: str = INPUT_TEMPLATE_V1,
) -> str:
    """Render either a legacy ``(title, abstract)`` tuple or ``PaperClassificationInput``."""
    if input_template == INPUT_TEMPLATE_V2:
        if isinstance(item, PaperClassificationInput):
            return build_doc_context_v2(item)
        title, abstract = item
        return build_doc_context_v2(
            PaperClassificationInput(title=title or "", abstract=abstract or "")
        )
    if isinstance(item, PaperClassificationInput):
        return _build_input_text(item.title, item.abstract)
    title, abstract = item
    return _build_input_text(title, abstract)


def _seq_or_empty(obj: Any, attr: str) -> tuple[Any, ...] | list[Any]:
    val = getattr(obj, attr, None)
    return val if isinstance(val, (list, tuple)) else ()


def extract_paper_classification_input(
    contents: PaperContents | None,
    *,
    title: str,
    abstract: str,
    keywords: list[str] | tuple[str, ...] | None = None,
    journal: str | None = None,
    front_matter_resolution: FrontMatterResolution | None = None,
    article_type: str | None = None,
) -> PaperClassificationInput:
    """Build a rich :class:`PaperClassificationInput` from already-parsed ``PaperContents``."""
    clean_title = _clean_str(title)
    clean_abstract = _clean_str(abstract)
    kw_list = keywords if isinstance(keywords, (list, tuple)) else ()
    kw_str = "; ".join(_clean_str(k) for k in kw_list[:12] if isinstance(k, str) and _clean_str(k))[
        :240
    ]
    journal_str = _clean_str(journal)[:160] if isinstance(journal, str) else ""

    raw_article_type = (
        article_type
        if isinstance(article_type, str) and article_type.strip()
        else getattr(getattr(contents, "preparsed_metadata", None), "article_type", None)
    )
    native_banner = (
        normalize_article_banner(raw_article_type.replace("-", " ").replace("_", " "))
        if isinstance(raw_article_type, str) and raw_article_type.strip()
        else ""
    )

    if contents is None:
        return PaperClassificationInput(
            title=clean_title,
            abstract=clean_abstract,
            banner=native_banner,
            journal=journal_str,
            keywords=kw_str,
        )

    from bibr.paper_contents import CanonicalSection

    sentences = _seq_or_empty(contents, "sentences")
    sections = _seq_or_empty(contents, "sections")
    raw_page_sizes = getattr(contents, "page_sizes", None)
    page_keys = (
        [int(p) for p in raw_page_sizes if isinstance(p, int) and p > 0]
        if isinstance(raw_page_sizes, dict)
        else []
    )
    sent_pages = [
        int(p)
        for s in sentences
        if isinstance((p := getattr(s, "page_number", None)), int) and p > 0
    ]
    front_page = min(page_keys) if page_keys else (min(sent_pages) if sent_pages else 1)

    # 1. Front-page article-type banner (from selected front-matter block,
    #    region summaries, or detected running headers).
    banner = ""
    if front_matter_resolution is not None:
        selected_block_id = getattr(front_matter_resolution, "selected_block_id", None)
        for cand in _seq_or_empty(front_matter_resolution, "candidates"):
            if selected_block_id is not None and getattr(cand, "block_id", None) not in (
                None,
                selected_block_id,
            ):
                continue
            if getattr(cand, "page", None) in (None, front_page):
                raw = getattr(cand, "raw_text", None)
                if isinstance(raw, str) and (b := normalize_article_banner(raw)):
                    banner = b
                    break
    if not banner:
        _NON_BANNER_LABELS = frozenset(
            {"reference", "reference_content", "footnote", "table", "figure", "formula"}
        )
        for summary in _seq_or_empty(contents, "region_summaries"):
            if getattr(summary, "page", None) not in (None, front_page):
                continue
            label = getattr(summary, "label", None)
            if isinstance(label, str) and label in _NON_BANNER_LABELS:
                continue
            bbox = getattr(summary, "bbox", None) or getattr(summary, "bbox_2d", None)
            if (
                isinstance(bbox, (list, tuple))
                and len(bbox) == 4
                and isinstance(bbox[1], (int, float))
                and bbox[1] > 400
            ):
                # Publisher rubrics sit near the top of the front page (y1 < 400 in 0..1000).
                continue
            # RegionSummary stores its text in `.content` (keep `.text_preview` as duck-type fallback).
            preview = getattr(summary, "content", None) or getattr(summary, "text_preview", None)
            if isinstance(preview, str) and (b := normalize_article_banner(preview)):
                banner = b
                break
    if not banner:
        for hdr in _seq_or_empty(contents, "detected_headers"):
            if isinstance(hdr, str) and (b := normalize_article_banner(hdr)):
                banner = b
                break
    if not banner and native_banner:
        banner = native_banner

    # 2. Ordered body section headings (up to 16 distinct non-empty real headings;
    #    skip synthetic float/footnote containers and the level-0 synthetic root).
    headings: list[str] = []
    seen_headings: set[str] = set()
    skip_types = {
        CanonicalSection.TITLE,
        CanonicalSection.ABSTRACT,
        CanonicalSection.KEYWORDS,
        CanonicalSection.FIGURE,
        CanonicalSection.TABLE,
        CanonicalSection.FOOTNOTE,
    }
    for sec in sections:
        if getattr(sec, "level", 1) == 0:
            continue
        if getattr(sec, "synthetic_kind", None):
            continue
        if getattr(sec, "section_type", None) in skip_types:
            continue
        raw_hdr = getattr(sec, "header", None)
        if not isinstance(raw_hdr, str):
            continue
        hdr = _clean_str(raw_hdr)
        if not hdr or len(hdr) > 100:
            continue
        low = hdr.casefold()
        if low in ("abstract", "summary", "keywords", "key words"):
            continue
        if low not in seen_headings:
            seen_headings.add(low)
            headings.append(hdr)
            if len(headings) >= 16:
                break
    headings_str = " | ".join(headings)[:350]

    # 3. Bucketed structural stats (only when the document actually has body sentences/pages).
    n_pages = len(raw_page_sizes) if isinstance(raw_page_sizes, dict) else 0
    if not n_pages and sent_pages:
        n_pages = max(sent_pages) - min(sent_pages) + 1

    stats_str = ""
    if sentences or n_pages:
        ref_sec_ids = {
            getattr(sec, "section_id", None)
            for sec in sections
            if getattr(sec, "section_type", None) == CanonicalSection.REFERENCES
        }
        total_chars = sum(
            len(t) for s in sentences if isinstance((t := getattr(s, "text", None)), str)
        )
        n_words = total_chars // 6
        native_refs = _seq_or_empty(contents, "native_references") or _seq_or_empty(
            contents, "native_ref_strings"
        )
        if native_refs:
            n_refs = len(native_refs)
        else:
            ref_sents = [s for s in sentences if getattr(s, "section_id", None) in ref_sec_ids]
            if not ref_sents:
                n_refs = 0
            else:
                # PDF reference regions are sentence-split (~3-5 sentences/entry),
                # inflating raw sentence counts. Count distinct paragraphs (one per
                # reference region/entry), or estimate from char length if merged.
                para_ids = {
                    p for s in ref_sents if (p := getattr(s, "paragraph_id", None)) is not None
                }
                if len(para_ids) > 1 or len(ref_sents) <= 4:
                    n_refs = len(para_ids) if para_ids else len(ref_sents)
                else:
                    ref_chars = sum(
                        len(t)
                        for s in ref_sents
                        if isinstance((t := getattr(s, "text", None)), str)
                    )
                    n_refs = max(1, ref_chars // 160)
        n_tables = len(_seq_or_empty(contents, "tables"))
        n_figs = len(_seq_or_empty(contents, "figures"))
        stats_str = format_doc_stats(
            n_pages=n_pages or None,
            n_words=n_words,
            n_refs=n_refs,
            n_visuals=n_tables + n_figs,
            has_abstract=len(clean_abstract) >= 80,
        )

    # 4. Opening body excerpt (only needed when abstract is absent or <120 chars).
    excerpt = ""
    if len(clean_abstract) < 120 and sentences:
        skip_excerpt_sec_ids = {
            getattr(sec, "section_id", None)
            for sec in sections
            if getattr(sec, "synthetic_kind", None)
            or getattr(sec, "section_type", None)
            in {
                CanonicalSection.TITLE,
                CanonicalSection.ABSTRACT,
                CanonicalSection.KEYWORDS,
                CanonicalSection.REFERENCES,
                CanonicalSection.FOOTNOTE,
                CanonicalSection.FIGURE,
                CanonicalSection.TABLE,
            }
        }
        chunks: list[str] = []
        acc = 0
        for sent in sentences:
            if getattr(sent, "section_id", None) in skip_excerpt_sec_ids:
                continue
            raw_txt = getattr(sent, "text", None)
            if not isinstance(raw_txt, str):
                continue
            txt = _clean_str(raw_txt)
            if len(txt) < 30:
                continue
            if "@" in txt and len(txt) < 200:
                continue
            chunks.append(txt)
            acc += len(txt)
            if acc >= 1000:
                break
        excerpt = " ".join(chunks)[:1000]

    return PaperClassificationInput(
        title=clean_title,
        abstract=clean_abstract,
        banner=banner[:100],
        journal=journal_str,
        keywords=kw_str,
        stats=stats_str[:160],
        headings=headings_str,
        excerpt=excerpt,
    )


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return np.asarray(e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-12))


def _safe_temp(t: float) -> float:
    val = float(t)
    return val if math.isfinite(val) and val > 0.0 else 1.0


def decode_paper_logits(
    l1_logits: np.ndarray,
    l2_logits: np.ndarray,
    pt_logits: np.ndarray,
    *,
    l1_classes: list[str],
    l2_classes: list[str],
    paper_type_classes: list[str],
    constrain_l2: bool = False,
    oecd_l1_temperature: float = 1.0,
    oecd_l2_temperature: float = 1.0,
    paper_type_temperature: float = 1.0,
) -> list[PaperClassificationPrediction]:
    """Decode raw 3-head logits with temperature scaling and optional strict L1->L2 hierarchy."""
    from bibr.structure.paper_classifier import OECD_L2_TO_L1

    l1_arr = np.asarray(l1_logits, dtype=np.float32) / _safe_temp(oecd_l1_temperature)
    l2_arr = np.asarray(l2_logits, dtype=np.float32) / _safe_temp(oecd_l2_temperature)
    pt_arr = np.asarray(pt_logits, dtype=np.float32) / _safe_temp(paper_type_temperature)

    l1_probs = _softmax_np(l1_arr, axis=-1)
    pt_probs = _softmax_np(pt_arr, axis=-1)

    n = l1_probs.shape[0]
    l1_pred_idx = np.argmax(l1_probs, axis=-1)

    if constrain_l2 and l1_classes and l2_classes:
        l1_to_idx = {name: i for i, name in enumerate(l1_classes)}
        parents = np.array(
            [l1_to_idx.get(OECD_L2_TO_L1.get(name, ""), -1) for name in l2_classes],
            dtype=np.int64,
        )
        # allowed[b, j] = (parent[j] == l1_pred[b]) or (parent[j] == -1)
        allowed = (parents[None, :] == l1_pred_idx[:, None]) | (parents[None, :] == -1)
        # Never mask out an entire row if predicted L1 has no L2 children in this class space.
        has_any = allowed.any(axis=1, keepdims=True)
        allowed = allowed | ~has_any
        masked_l2 = np.where(allowed, l2_arr, -1e9)
        l2_cond_probs = _softmax_np(masked_l2, axis=-1)
        # Exact joint probability P(L1, L2) = P(L1) * P(L2 | L1), so L2 confidence is
        # bounded by L1 confidence and never overstates certainty on an uncertain L1.
        l1_top = l1_probs.max(axis=-1, keepdims=True)
        l2_probs = l2_cond_probs * l1_top
    else:
        l2_probs = _softmax_np(l2_arr, axis=-1)

    results: list[PaperClassificationPrediction] = []
    for i in range(n):
        l1_lbl = l1_classes[int(l1_pred_idx[i])] if l1_classes else ""
        l1_sc = float(l1_probs[i].max())
        l2_lbl = l2_classes[int(np.argmax(l2_probs[i]))] if l2_classes else ""
        l2_sc = float(l2_probs[i].max())
        pt_lbl = paper_type_classes[int(np.argmax(pt_probs[i]))] if paper_type_classes else ""
        pt_sc = float(pt_probs[i].max())
        results.append(
            PaperClassificationPrediction(
                oecd_l1=l1_lbl,
                oecd_l1_score=l1_sc,
                oecd_l2=l2_lbl,
                oecd_l2_score=l2_sc,
                paper_type=pt_lbl,
                paper_type_score=pt_sc,
            )
        )
    return results


def apply_paper_classification_gates(
    oecd_l1: str,
    l1_score: float,
    oecd_l2: str,
    l2_score: float,
    paper_type: str,
    pt_score: float,
    *,
    l1_min_confidence: float = 0.0,
    l2_min_confidence: float = 0.5,
) -> tuple[str, str, str, float | None, float | None]:
    """Apply OECD L1/L2 confidence gates and parent-child taxonomy consistency.

    Shared between the PDF core-metadata extractor and native-metadata
    (JATS/HTML/ePub) post-parse classification so both paths enforce identical
    confidence abstention and ``OECD_L2_TO_L1`` hierarchy checks.
    """
    paper_type_confidence: float | None = pt_score
    oecd_confidence: float | None = l1_score

    if oecd_l1 and l1_score < l1_min_confidence:
        oecd_l1 = ""
        oecd_l2 = ""
        oecd_confidence = None

    if oecd_l2 and l2_score < l2_min_confidence:
        oecd_l2 = ""

    if oecd_l2:
        from bibr.structure.paper_classifier import OECD_L2_TO_L1

        parent = OECD_L2_TO_L1.get(oecd_l2)
        if parent is None:
            oecd_l2 = ""
        elif not oecd_l1:
            oecd_l1 = parent
        elif parent != oecd_l1:
            logger.info(
                "classifier heads disagree: OECD L2 '%s' belongs to '%s', not '%s'; "
                "dropping the subdomain",
                oecd_l2,
                parent,
                oecd_l1,
            )
            oecd_l2 = ""

    return paper_type, oecd_l1, oecd_l2, paper_type_confidence, oecd_confidence


def load_paper_classifier(
    model_id: str,
    revision: str = "main",
    device: str | None = None,
    settings: GlobalSettings | None = None,
) -> PaperClassifier:
    """Load the paper classifier on the runtime ``ML_RUNTIME`` selects.

    Returns an object exposing ``classify_batch(items)`` —
    :class:`~bibr.structure.paper_classifier_onnx.OnnxPaperClassifierModel` or
    :class:`~bibr.structure.paper_classifier_model.PaperClassifierModel`.
    Raises :class:`~bibr.exceptions.ConfigurationError` when neither runtime
    is available.
    """
    from bibr.utils.ml_runtime import find_onnx_bundle, hub_bundle_hint, resolve_runtime
    from bibr.utils.model_overrides import is_model_override

    if settings is None:
        from bibr.config import snapshot_settings

        settings = snapshot_settings()
    resolved = resolve_runtime(
        "paper classifier",
        settings=settings,
        # An override tells a network failure from a missing bundle (bibr.utils.model_overrides).
        bundle=lambda: find_onnx_bundle(
            model_id,
            revision,
            label="paper classifier",
            raise_transient=is_model_override(settings, "ML_PAPER_CLASSIFIER_MODEL_ID"),
        ),
        bundle_hint=hub_bundle_hint("ML_PAPER_CLASSIFIER_MODEL_ID", model_id, revision),
    )
    if resolved[0] == "onnx":
        from bibr.structure.paper_classifier_onnx import OnnxPaperClassifierModel

        bundle = resolved[1]
        logger.info("Paper classifier runtime: onnx")
        logger.debug("Paper classifier bundle: %s", bundle)
        model = OnnxPaperClassifierModel(bundle, device=device)
        if is_model_override(settings, "ML_PAPER_CLASSIFIER_MODEL_ID"):
            model.check_graph()  # a candidate's graph is probed at load; the default is not
        return model

    from bibr.structure.paper_classifier_model import PaperClassifierModel

    logger.info("Paper classifier runtime: torch (%s@%s)", model_id, revision)
    return PaperClassifierModel.from_pretrained(model_id, revision=revision, device=device)

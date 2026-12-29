"""Gold-free aspect scorers for URLs, cross-references, integrity statements,
equations/statistics, and author affiliations.

Every scorer returns BOTH:
- **Simple explanatory metrics** (counts, exact match rates, precision/recall/F1,
  clear error rates like ``url_truncated_rate`` or ``overrun_rate``).
- **Advanced structural/normalized metrics** (normalized URL F1, span IoU F1,
  multiset token F1, canonical LaTeX NED, fragmentation & bleed rates).

No private corpora or external dependencies beyond ``rapidfuzz`` + stdlib.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from rapidfuzz.distance import Levenshtein

from evaluation.validation_metrics import (
    _greedy_match_pairs,
    _normalize_name,
    _normalize_nfkc_text,
    _strip_punctuation,
    match_references,
    tokenize,
)

# Per-family scorer versions so aspect scorer changes do not break metadata
# compare_runs comparisons.
ASPECT_METRICS_VERSION = 2
ASPECT_FAMILY_VERSIONS: dict[str, int] = {
    "urls": 1,
    "xref": 2,
    "statements": 1,
    "equations": 2,
    "affiliations": 1,
}

# ---------------------------------------------------------------------------
# Shared PRF helper
# ---------------------------------------------------------------------------


def _prf(tp: int, n_pred: int, n_gold: int) -> tuple[float | None, float | None, float | None]:
    if n_pred == 0 and n_gold == 0:
        return (None, None, None)
    if n_gold == 0:
        return (0.0, None, 0.0)
    if n_pred == 0:
        return (0.0, 0.0, 0.0)
    p = tp / n_pred
    r = tp / n_gold
    f1 = 0.0 if (p + r) == 0.0 else 2.0 * p * r / (p + r)
    return (round(p, 4), round(r, 4), round(f1, 4))


def _set_prf(pred: set[Any], gold: set[Any]) -> tuple[float | None, float | None, float | None]:
    return _prf(len(pred & gold), len(pred), len(gold))


# ---------------------------------------------------------------------------
# 1. URL extraction metrics
# ---------------------------------------------------------------------------


_URL_INVISIBLE_CHARS = str.maketrans("", "", "\u200b\u200c\u200d\u2060\ufeff\u00ad")


def normalize_url(url: str) -> str:
    """Canonicalize a URL for normalized comparison (scheme/host/www/trailing slash)."""
    raw = str(url or "").translate(_URL_INVISIBLE_CHARS).strip().rstrip(".,;:!?)]}>")
    if not raw:
        return ""
    if "://" not in raw and not raw.lower().startswith("mailto:"):
        raw = "https://" + raw
    parts = urlsplit(raw)
    scheme = "https" if parts.scheme.lower() in ("http", "https") else parts.scheme.lower()
    netloc = parts.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = re.sub(r"/+", "/", parts.path).rstrip("/")
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def _extract_url_entries(
    items: Sequence[str | Mapping[str, Any]],
) -> tuple[list[str], list[str], list[str], bool, bool]:
    """Extract (all_urls, table_urls, furniture_urls, saw_table_where, saw_furniture_where)."""
    all_urls: list[str] = []
    table_urls: list[str] = []
    furniture_urls: list[str] = []
    saw_table = False
    saw_furniture = False
    for item in items:
        if isinstance(item, Mapping):
            raw = str(item.get("url") or item.get("href") or "").strip()
            where = str(item.get("where") or "").strip().lower()
            if where == "table":
                saw_table = True
            elif where == "furniture":
                saw_furniture = True
            if raw:
                all_urls.append(raw)
                if where == "table" or item.get("table_id") is not None:
                    table_urls.append(raw)
                if where == "furniture":
                    furniture_urls.append(raw)
        else:
            raw = str(item).strip()
            if raw:
                all_urls.append(raw)
    return all_urls, table_urls, furniture_urls, saw_table, saw_furniture


def score_urls(
    pred_urls: Sequence[str | Mapping[str, Any]],
    gold_urls: Sequence[str | Mapping[str, Any]],
    *,
    pred_table_urls: Sequence[str] | None = None,
    gold_table_urls: Sequence[str] | None = None,
    pred_furniture_urls: Sequence[str] | None = None,
    gold_furniture_urls: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Score extracted URLs against gold URLs (simple exact/truncation + normalized F1).

    Accepts either plain URL strings or Schema v13 ``url[]`` dicts carrying ``url`` and
    ``where`` (``"body"`` | ``"references"`` | ``"table"`` | ``"furniture"``), so drops
    of furniture URLs (``text_id=None``) are explicitly measured.
    """
    p_all, p_tab_auto, p_furn_auto, p_saw_tab, p_saw_furn = _extract_url_entries(pred_urls)
    g_all, g_tab_auto, g_furn_auto, g_saw_tab, g_saw_furn = _extract_url_entries(gold_urls)

    p_exact = set(p_all)
    g_exact = set(g_all)
    ex_p, ex_r, ex_f1 = _set_prf(p_exact, g_exact)

    p_norm = {normalize_url(u) for u in p_exact if normalize_url(u)}
    g_norm = {normalize_url(u) for u in g_exact if normalize_url(u)}
    nm_p, nm_r, nm_f1 = _set_prf(p_norm, g_norm)

    # Simple truncation diagnostic: predicted normalized URL is a strict prefix of a gold URL
    # (catches PDF line-wrap URL chopping).
    truncated = sum(
        1
        for pu in p_norm
        if pu not in g_norm and any(gu.startswith(pu) and len(gu) > len(pu) for gu in g_norm)
    )
    trunc_rate = round(truncated / len(p_norm), 4) if p_norm else 0.0

    table_f1: float | None = None
    if (
        pred_table_urls is not None
        or gold_table_urls is not None
        or p_saw_tab
        or g_saw_tab
        or p_tab_auto
        or g_tab_auto
    ):
        pt = {
            normalize_url(u)
            for u in (pred_table_urls if pred_table_urls is not None else p_tab_auto)
            if normalize_url(u)
        }
        gt = {
            normalize_url(u)
            for u in (gold_table_urls if gold_table_urls is not None else g_tab_auto)
            if normalize_url(u)
        }
        _, _, table_f1 = _set_prf(pt, gt)

    furniture_recall: float | None = None
    furniture_f1: float | None = None
    if (
        pred_furniture_urls is not None
        or gold_furniture_urls is not None
        or p_saw_furn
        or g_saw_furn
        or p_furn_auto
        or g_furn_auto
    ):
        pf = {
            normalize_url(u)
            for u in (pred_furniture_urls if pred_furniture_urls is not None else p_furn_auto)
            if normalize_url(u)
        }
        gf = {
            normalize_url(u)
            for u in (gold_furniture_urls if gold_furniture_urls is not None else g_furn_auto)
            if normalize_url(u)
        }
        _, furniture_recall, furniture_f1 = _set_prf(pf, gf)

    return {
        "n_pred_urls": len(p_exact),
        "n_gold_urls": len(g_exact),
        "url_exact_precision": ex_p,
        "url_exact_recall": ex_r,
        "url_exact_f1": ex_f1,
        "url_norm_precision": nm_p,
        "url_norm_recall": nm_r,
        "url_norm_f1": nm_f1,
        "url_truncated_count": truncated,
        "url_truncated_rate": trunc_rate,
        "url_table_f1": table_f1,
        "url_furniture_recall": furniture_recall,
        "url_furniture_f1": furniture_f1,
    }


# ---------------------------------------------------------------------------
# 2. Cross-reference / in-text citation linking metrics
# ---------------------------------------------------------------------------


def _span_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter == 0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


_FIG_TAB_PREFIX_RE = re.compile(
    r"^(?:f\s*i\s*g\s*u\s*r\s*e|f\s*i\s*g|t\s*a\s*b\s*l\s*e|t\s*a\s*b)\.?\s*",
    re.IGNORECASE,
)
_PANEL_SUFFIX_RE = re.compile(r"^(\d+)[a-z]$")


def _xref_kind(row: Mapping[str, Any]) -> str:
    return str(row.get("xref_type") or row.get("target_type") or row.get("kind") or "bib").lower()


_UNMATCHED_PRED_BIB_PREFIX = "__unmatched_pred_bib__:"
_MARKER_YEAR_RE = re.compile(r"(?<!\d)(?:1[3-9]|20)\d{2}[a-z]?(?!\d)")
_MARKER_STOPWORDS = frozenset({"et", "al", "and", "und", "see", "cf", "eg", "ie", "in"})


def _bib_entry_id(entry: Mapping[str, Any], idx: int) -> str:
    for key in ("bib_id", "id", "ref_id", "index"):
        val = entry.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return str(idx + 1)


def _align_bib_ids(
    pred_bibs: Sequence[Mapping[str, Any]],
    gold_bibs: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """Map predicted bibliography IDs to gold bibliography IDs by bibliographic identity.

    Uses ``match_references`` (DOI -> title -> year/volume/page -> first-author+year ->
    unstructured string). Unmatched predicted IDs map to a unique sentinel so they never
    accidentally collide with an unrelated gold entry sharing the same positional number.
    """
    match = match_references([dict(b) for b in pred_bibs], [dict(b) for b in gold_bibs])
    mapping: dict[str, str] = {}
    for gi, pi in match.pairs:
        p_id = _bib_entry_id(pred_bibs[pi], pi)
        g_id = _bib_entry_id(gold_bibs[gi], gi)
        mapping[p_id] = g_id
    for pi, entry in enumerate(pred_bibs):
        p_id = _bib_entry_id(entry, pi)
        if p_id not in mapping:
            mapping[p_id] = f"{_UNMATCHED_PRED_BIB_PREFIX}{p_id}"
    return mapping


def _xref_target(
    row: Mapping[str, Any],
    kind: str = "bib",
    id_to_label: Mapping[str, str] | None = None,
    *,
    strict_id_map: bool = False,
) -> str | None:
    raw: str | None = None
    for key in ("target_id", "target", "bib_id", "figure_id", "table_id"):
        val = row.get(key)
        if val is not None and str(val).strip() != "":
            raw = str(val).strip()
            break
    if raw is None:
        return None
    if id_to_label is not None:
        if raw in id_to_label:
            raw = id_to_label[raw]
        elif strict_id_map:
            raw = f"{_UNMATCHED_PRED_BIB_PREFIX}{raw}"
    if kind in ("figure", "table"):
        norm = _FIG_TAB_PREFIX_RE.sub("", raw).strip().rstrip(".").lower()
        m = _PANEL_SUFFIX_RE.match(norm)
        if m:
            norm = m.group(1)
        return norm or None
    return raw


def _xref_surface(row: Mapping[str, Any], kind: str = "bib") -> str:
    for key in ("contents", "marker", "text", "surface"):
        val = row.get(key)
        if val is not None and str(val).strip():
            s = str(val).strip().lower()
            if kind in ("figure", "table"):
                s = _FIG_TAB_PREFIX_RE.sub("", s).strip().rstrip(".")
            return s
    return ""


def _norm_marker(surface: str) -> str:
    cleaned = unicodedata.normalize("NFKC", surface).casefold()
    cleaned = re.sub(r"[–—−]", "-", cleaned)
    cleaned = cleaned.strip(" \t\n()[]{}.,;:")
    return re.sub(r"\s+", " ", cleaned)


def _markers_compatible(p_surf: str, g_surf: str, kind: str) -> float:
    """Return surface compatibility in ``[0, 1]`` between two non-empty citation markers.

    Prevents completely unrelated markers (e.g. ``"Smith, 2020"`` vs ``"Unrelated, 1999"``
    or ``"[3]"`` vs ``"[9]"``) from matching solely because they happen to carry the same
    positional ``bib_id``.
    """
    pn = _norm_marker(p_surf)
    gn = _norm_marker(g_surf)
    if not pn or not gn:
        return 0.0
    if pn == gn:
        return 1.0
    if kind != "bib":
        return 0.0

    # Purely numeric citation markers (e.g. "[3]" vs "[9]") must carry the same number.
    if pn.isdigit() and gn.isdigit():
        return 1.0 if pn == gn else 0.0

    p_years = {m.group(0) for m in _MARKER_YEAR_RE.finditer(pn)}
    g_years = {m.group(0) for m in _MARKER_YEAR_RE.finditer(gn)}
    # Allow matching base year when one side carries a suffix ("2020a" vs "2020")
    if (
        p_years
        and g_years
        and not (p_years & g_years)
        and not ({y[:4] for y in p_years} & {y[:4] for y in g_years})
    ):
        return 0.0

    p_words = [
        t
        for t in tokenize(pn)
        if not t.isdigit() and not _MARKER_YEAR_RE.fullmatch(t) and t not in _MARKER_STOPWORDS
    ]
    g_words = [
        t
        for t in tokenize(gn)
        if not t.isdigit() and not _MARKER_YEAR_RE.fullmatch(t) and t not in _MARKER_STOPWORDS
    ]
    if p_words and g_words:
        p_set, g_set = set(p_words), set(g_words)
        shared = p_set & g_set
        if not shared:
            # Handle minor diacritic/OCR spelling variant on the same lead surname.
            lead_sim = Levenshtein.normalized_similarity(p_words[0], g_words[0])
            if lead_sim >= 0.85 and (not p_years or not g_years or bool(p_years & g_years)):
                return round(0.85 * lead_sim, 4)
            return 0.0
        jacc = len(shared) / len(p_set | g_set)
        return round(0.75 + 0.2 * jacc, 4) if jacc >= 0.5 or p_words[0] == g_words[0] else 0.0

    # One numeric marker vs one author-year marker (or incompatible numeric forms).
    return 0.0


def score_xrefs(
    pred_xrefs: Sequence[Mapping[str, Any]],
    gold_xrefs: Sequence[Mapping[str, Any]],
    *,
    min_span_iou: float = 0.5,
    pred_figures: Sequence[Mapping[str, Any]] | None = None,
    pred_tables: Sequence[Mapping[str, Any]] | None = None,
    pred_bibs: Sequence[Mapping[str, Any]] | None = None,
    gold_bibs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score in-text citations and figure/table cross-references.

    Matches xrefs per kind using character-offset span IoU (when ``text_id`` +
    ``start``/``end`` are present) or marker-surface compatibility fallback.
    When ``pred_bibs`` and ``gold_bibs`` are supplied, predicted ``bib`` target
    IDs are aligned to gold ``bib`` IDs by bibliographic identity (DOI, title,
    coordinates, or author+year) so bibliography renumbering does not penalize
    correctly linked citations and swapped bibliography rows are caught.
    When ``pred_figures`` / ``pred_tables`` are supplied (Schema v13), integer
    ``target_id`` foreign keys are dereferenced through each object's ``label``
    so ``target_id`` aligns with gold label strings like ``"Figure 2"``.
    """
    bib_aligned = pred_bibs is not None and gold_bibs is not None
    label_maps: dict[str, dict[str, str]] = {
        "figure": {
            str(f["figure_id"]): str(f["label"])
            for f in (pred_figures or [])
            if f.get("figure_id") is not None and f.get("label")
        },
        "table": {
            str(t["table_id"]): str(t["label"])
            for t in (pred_tables or [])
            if t.get("table_id") is not None and t.get("label")
        },
    }
    if bib_aligned:
        assert pred_bibs is not None and gold_bibs is not None
        label_maps["bib"] = _align_bib_ids(pred_bibs, gold_bibs)

    def _score_kind(kind: str) -> dict[str, Any]:
        preds = [r for r in pred_xrefs if _xref_kind(r) == kind]
        golds = [r for r in gold_xrefs if _xref_kind(r) == kind]
        id_map = label_maps.get(kind)
        strict_map = kind == "bib" and bib_aligned
        n_p, n_g = len(preds), len(golds)
        if n_p == 0 and n_g == 0:
            return {
                "n_pred": 0,
                "n_gold": 0,
                "span_f1": None,
                "link_f1": None,
                "target_acc": None,
                "unlinked_rate": None,
            }

        pairs_scored: list[tuple[float, int, int]] = []
        for gi, g in enumerate(golds):
            g_tid = g.get("text_id")
            g_start, g_end = g.get("start"), g.get("end")
            g_surf = _xref_surface(g, kind)
            g_tgt = _xref_target(g, kind)
            for pi, p in enumerate(preds):
                p_tid = p.get("text_id")
                if g_tid is not None and p_tid is not None and p_tid != g_tid:
                    continue
                p_start, p_end = p.get("start"), p.get("end")
                p_tgt = _xref_target(p, kind, id_map, strict_id_map=strict_map)
                sim = 0.0
                if (
                    isinstance(g_start, int)
                    and isinstance(g_end, int)
                    and isinstance(p_start, int)
                    and isinstance(p_end, int)
                ):
                    iou = _span_iou(p_start, p_end, g_start, g_end)
                    if iou >= min_span_iou:
                        sim = iou
                else:
                    p_surf = _xref_surface(p, kind)
                    if g_surf and p_surf:
                        compat = _markers_compatible(p_surf, g_surf, kind)
                        if compat > 0.0:
                            sim = compat if p_tgt == g_tgt else round(0.7 * compat, 4)
                    elif g_tgt is not None and p_tgt == g_tgt:
                        sim = 0.8
                if sim > 0.0:
                    # Slight boost when target matches so ambiguous ties pick the linked hit.
                    bonus = 0.05 if (p_tgt == g_tgt and g_tgt is not None) else 0.0
                    pairs_scored.append((sim + bonus, gi, pi))

        matched = _greedy_match_pairs(pairs_scored)
        _, _, span_f1 = _prf(len(matched), n_p, n_g)

        target_eval = 0
        target_ok = 0
        unlinked = 0
        for gi, pi in matched:
            g_tgt = _xref_target(golds[gi], kind)
            p_tgt = _xref_target(preds[pi], kind, id_map, strict_id_map=strict_map)
            if g_tgt is None:
                continue
            target_eval += 1
            if p_tgt is None:
                unlinked += 1
            elif p_tgt == g_tgt:
                target_ok += 1

        # End-to-end link F1 counts only spans linked to the exact gold target.
        _, _, link_f1 = _prf(target_ok, n_p, n_g)
        target_acc = round(target_ok / target_eval, 4) if target_eval else None
        unlinked_rate = round(unlinked / target_eval, 4) if target_eval else None
        return {
            "n_pred": n_p,
            "n_gold": n_g,
            "span_f1": span_f1,
            "link_f1": link_f1,
            "target_acc": target_acc,
            "unlinked_rate": unlinked_rate,
        }

    bib = _score_kind("bib")
    fig = _score_kind("figure")
    tab = _score_kind("table")
    return {
        "xref_bib_f1": bib["link_f1"],
        "xref_span_f1": bib["span_f1"],
        "xref_target_acc": bib["target_acc"],
        "xref_unlinked_rate": bib["unlinked_rate"],
        "xref_figure_f1": fig["link_f1"],
        "xref_table_f1": tab["link_f1"],
        "by_kind": {"bib": bib, "figure": fig, "table": tab},
    }


# ---------------------------------------------------------------------------
# 3. Research-integrity statement metrics (COI / funding / ethics / data / ...)
# ---------------------------------------------------------------------------

STATEMENT_TYPES: tuple[str, ...] = (
    "coi",
    "funding",
    "ethics",
    "data_availability",
    "author_contributions",
    "acknowledgment",
)


def _statement_token_scores(pred_text: str, gold_text: str) -> dict[str, float | None]:
    p_toks = tokenize(pred_text)
    g_toks = tokenize(gold_text)
    if not g_toks and not p_toks:
        return {"token_f1": None, "overrun_rate": None, "underrun_rate": None}
    if not g_toks:
        return {"token_f1": 0.0, "overrun_rate": 1.0, "underrun_rate": 0.0}
    if not p_toks:
        return {"token_f1": 0.0, "overrun_rate": 0.0, "underrun_rate": 1.0}
    pc = Counter(p_toks)
    gc = Counter(g_toks)
    overlap = sum((pc & gc).values())
    prec = overlap / len(p_toks)
    rec = overlap / len(g_toks)
    f1 = 0.0 if (prec + rec) == 0.0 else 2.0 * prec * rec / (prec + rec)
    overrun = (len(p_toks) - overlap) / len(p_toks)
    underrun = (len(g_toks) - overlap) / len(g_toks)
    return {
        "token_f1": round(f1, 4),
        "overrun_rate": round(overrun, 4),
        "underrun_rate": round(underrun, 4),
    }


def score_statements(
    pred_docs: Sequence[Mapping[str, str | None]],
    gold_docs: Sequence[Mapping[str, str | None]],
    *,
    statement_types: Sequence[str] = STATEMENT_TYPES,
) -> dict[str, Any]:
    """Score research-integrity statements across a cohort of paired papers.

    Each element in ``pred_docs`` / ``gold_docs`` maps statement type (e.g.
    ``"coi"``, ``"funding"``, ``"data_availability"``) to its text (or ``None``/``""``
    when absent).
    """
    if len(pred_docs) != len(gold_docs):
        raise ValueError("pred_docs and gold_docs must have the same length")

    by_type: dict[str, dict[str, Any]] = {}
    all_tp = all_fp = all_fn = all_tn = 0
    all_f1s: list[float] = []
    all_overruns: list[float] = []

    for stype in statement_types:
        tp = fp = fn = tn = 0
        tok_f1s: list[float] = []
        overruns: list[float] = []
        underruns: list[float] = []
        for p_doc, g_doc in zip(pred_docs, gold_docs, strict=True):
            p_txt = (p_doc.get(stype) or "").strip()
            g_txt = (g_doc.get(stype) or "").strip()
            p_has = bool(p_txt)
            g_has = bool(g_txt)
            if p_has and g_has:
                tp += 1
                ts = _statement_token_scores(p_txt, g_txt)
                if ts["token_f1"] is not None:
                    tok_f1s.append(ts["token_f1"])
                if ts["overrun_rate"] is not None:
                    overruns.append(ts["overrun_rate"])
                if ts["underrun_rate"] is not None:
                    underruns.append(ts["underrun_rate"])
            elif p_has and not g_has:
                fp += 1
            elif not p_has and g_has:
                fn += 1
            else:
                tn += 1

        all_tp += tp
        all_fp += fp
        all_fn += fn
        all_tn += tn
        all_f1s.extend(tok_f1s)
        all_overruns.extend(overruns)

        prec, rec, f1 = _prf(tp, tp + fp, tp + fn)
        n_total = tp + fp + fn + tn
        by_type[stype] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "exact_presence_acc": round((tp + tn) / n_total, 4) if n_total else None,
            "presence_precision": prec,
            "presence_recall": rec,
            "presence_f1": f1,
            "token_f1": round(sum(tok_f1s) / len(tok_f1s), 4) if tok_f1s else None,
            "overrun_rate": round(sum(overruns) / len(overruns), 4) if overruns else None,
            "underrun_rate": round(sum(underruns) / len(underruns), 4) if underruns else None,
        }

    m_prec, m_rec, m_f1 = _prf(all_tp, all_tp + all_fp, all_tp + all_fn)
    total_cells = all_tp + all_fp + all_fn + all_tn
    return {
        "presence_precision": m_prec,
        "presence_recall": m_rec,
        "presence_f1": m_f1,
        "exact_presence_acc": (round((all_tp + all_tn) / total_cells, 4) if total_cells else None),
        "token_f1": round(sum(all_f1s) / len(all_f1s), 4) if all_f1s else None,
        "overrun_rate": round(sum(all_overruns) / len(all_overruns), 4) if all_overruns else None,
        "counts": {"tp": all_tp, "fp": all_fp, "fn": all_fn, "tn": all_tn},
        "by_type": by_type,
    }


# ---------------------------------------------------------------------------
# 4. Equation & statistical triple metrics
# ---------------------------------------------------------------------------

_LATEX_SPACING_RE = re.compile(
    r"\\(?:[,;!:]|(?:quad|qquad|left|right|displaystyle|textstyle|scriptstyle|scriptscriptstyle|limits|nolimits|[Bb]igg?[lrm]?)(?![A-Za-z]))"
)
_LATEX_TAG_RE = re.compile(r"\\tag\*?\s*\{[^{}]*\}")


def canonicalize_formula(formula: str) -> str:
    """Canonicalize LaTeX/math string for fair comparison (whitespace, wrappers, spacing)."""
    text = unicodedata.normalize("NFKC", str(formula or "")).strip()
    if text.startswith("$$") and text.endswith("$$") and len(text) >= 4:
        text = text[2:-2]
    elif text.startswith("$") and text.endswith("$") and len(text) >= 2:
        text = text[1:-1]
    elif text.startswith(r"\[") and text.endswith(r"\]"):
        text = text[2:-2]
    text = _LATEX_TAG_RE.sub("", text)
    text = _LATEX_SPACING_RE.sub("", text)
    text = text.replace("\u2212", "-").replace("\u2013", "-")
    text = re.sub(r"\s+", "", text)
    return text


def _stat_triple_key(eq: Mapping[str, Any]) -> tuple[str, ...] | None:
    """Extract canonical statistical test signature (e.g. t(df)=val, p=pval) if present."""
    test = str(eq.get("test") or eq.get("stat_type") or "").strip().lower()
    stat_val = eq.get("statistic") if eq.get("statistic") is not None else eq.get("value")
    p_val = eq.get("p_value") if eq.get("p_value") is not None else eq.get("p")
    df = eq.get("df")
    if not test and stat_val is None and p_val is None:
        return None

    def _norm_num(v: Any) -> str:
        if v is None:
            return ""
        s = str(v).strip().replace("\u2212", "-")
        try:
            return f"{float(s):.4g}"
        except ValueError:
            return s.lower()

    df_str = ",".join(_norm_num(x) for x in df) if isinstance(df, (list, tuple)) else _norm_num(df)
    return (test, df_str, _norm_num(stat_val), _norm_num(p_val))


def _extract_formula_text(eq: Mapping[str, Any]) -> str:
    """Extract formula text from Schema v13 ``equation[]``/``stat[]`` or legacy ``eq[]`` fields."""
    for key in ("latex", "formula", "text", "verbatim"):
        val = eq.get(key)
        if val is not None and str(val).strip():
            return str(val)
    lhs = str(eq.get("lhs") or "").strip()
    comp = str(eq.get("comp") or "").strip()
    rhs = str(eq.get("rhs") or "").strip()
    if lhs and comp and rhs:
        df = eq.get("df")
        lhs_full = f"{lhs}({df})" if df is not None and str(df).strip() else lhs
        return f"{lhs_full} {comp} {rhs}"
    return ""


def score_equations(
    pred_eqs: Sequence[Mapping[str, Any]],
    gold_eqs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score extracted equations and reported statistical test triples."""
    n_p, n_g = len(pred_eqs), len(gold_eqs)
    count_ratio = (
        1.0
        if (n_p == 0 and n_g == 0)
        else (0.0 if (n_p == 0 or n_g == 0) else round(min(n_p, n_g) / max(n_p, n_g), 4))
    )
    count_exact = 1.0 if n_p == n_g else 0.0

    # Statistical triples (simple exact multiset F1 — directly tracks Metacheck statcheck inputs).
    p_stats = [k for eq in pred_eqs if (k := _stat_triple_key(eq)) is not None]
    g_stats = [k for eq in gold_eqs if (k := _stat_triple_key(eq)) is not None]
    pc, gc = Counter(p_stats), Counter(g_stats)
    stat_tp = sum((pc & gc).values())
    stat_p, stat_r, stat_f1 = _prf(stat_tp, len(p_stats), len(g_stats))

    # Formula matching via bipartite greedy on canonicalized formula NED.
    p_forms = [canonicalize_formula(_extract_formula_text(eq)) for eq in pred_eqs]
    g_forms = [canonicalize_formula(_extract_formula_text(eq)) for eq in gold_eqs]
    p_forms = [f for f in p_forms if f]
    g_forms = [f for f in g_forms if f]

    n_matched_formulas = 0
    if not g_forms and not p_forms:
        formula_norm_match: float | None = None
        formula_ned: float | None = None
        formula_ned_matched: float | None = None
    elif not g_forms or not p_forms:
        formula_norm_match = 0.0
        formula_ned = 0.0
        formula_ned_matched = 0.0
    else:
        scored: list[tuple[float, int, int]] = []
        for gi, gf in enumerate(g_forms):
            for pi, pf in enumerate(p_forms):
                sim = Levenshtein.normalized_similarity(pf, gf)
                if sim > 0.0:
                    scored.append((sim, gi, pi))
        matched = _greedy_match_pairs(scored)
        n_matched_formulas = len(matched)
        exact_hits = sum(1 for gi, pi in matched if p_forms[pi] == g_forms[gi])
        ned_sum = sum(
            Levenshtein.normalized_similarity(p_forms[pi], g_forms[gi]) for gi, pi in matched
        )
        denom = max(len(p_forms), len(g_forms))
        formula_norm_match = round(exact_hits / denom, 4)
        formula_ned = round(ned_sum / denom, 4)
        formula_ned_matched = round(ned_sum / n_matched_formulas, 4) if n_matched_formulas else 0.0

    return {
        "n_pred_eqs": n_p,
        "n_gold_eqs": n_g,
        "n_pred_formulas": len(p_forms),
        "n_gold_formulas": len(g_forms),
        "n_matched_formulas": n_matched_formulas,
        "eq_count_ratio": count_ratio,
        "eq_count_exact": count_exact,
        "stat_triple_precision": stat_p,
        "stat_triple_recall": stat_r,
        "stat_triple_exact_f1": stat_f1,
        "formula_norm_match": formula_norm_match,
        "formula_ned": formula_ned,
        "formula_ned_matched": formula_ned_matched,
    }


# ---------------------------------------------------------------------------
# 5. Structured affiliation metrics (linkage, fragmentation, bleed, ROR)
# ---------------------------------------------------------------------------

_EMAIL_IN_TEXT_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ORCID_IN_TEXT_RE = re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b", re.IGNORECASE)


def _norm_affil(text: str) -> str:
    return _strip_punctuation(_normalize_nfkc_text(text))


def _extract_author_affil_pairs(
    affiliations: Sequence[Mapping[str, Any]],
    authors: Sequence[Mapping[str, Any]],
) -> set[tuple[str, str]]:
    """Extract ``(normalized_family, normalized_affil)`` pairs from either linkage direction:
    - Schema v13: ``affiliation[].author_ids`` -> ``author[].author_id``
    - Gold schema: ``author[].aff_ids`` (or ``affiliation_ids``) -> ``affiliation[].aff_id`` / ``affiliation_id``
    """
    by_author_id = {
        a.get("author_id"): _normalize_name(str(a.get("family") or a.get("literal") or ""))
        for a in authors
        if a.get("author_id") is not None
    }
    pairs: set[tuple[str, str]] = {
        (by_author_id[aid], _norm_affil(str(aff.get("text") or "")))
        for aff in affiliations
        for aid in (aff.get("author_ids") or [])
        if by_author_id.get(aid) and _norm_affil(str(aff.get("text") or ""))
    }
    if pairs:
        return pairs
    by_aff_id = {
        (
            aff.get("aff_id") if aff.get("aff_id") is not None else aff.get("affiliation_id")
        ): _norm_affil(str(aff.get("text") or ""))
        for aff in affiliations
    }
    for a in authors:
        fam = _normalize_name(str(a.get("family") or a.get("literal") or ""))
        if not fam:
            continue
        for aff_id in a.get("aff_ids") or a.get("affiliation_ids") or []:
            txt = by_aff_id.get(aff_id)
            if txt:
                pairs.add((fam, txt))
    return pairs


def _norm_ror(value: object) -> str:
    raw = str(value or "").strip().lower().rstrip("/")
    for prefix in ("https://ror.org/", "http://ror.org/"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
            break
    return raw.strip("/")


def score_affiliations(
    pred_affiliations: Sequence[Mapping[str, Any]],
    gold_affiliations: Sequence[Mapping[str, Any]],
    *,
    pred_authors: Sequence[Mapping[str, Any]] | None = None,
    gold_authors: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score Schema v13 ``affiliation[]`` rows (exact, token F1, author linkage,
    fragmentation, bleed, country & ROR exact match)."""
    p_texts = [_norm_affil(str(a.get("text") or "")) for a in pred_affiliations]
    g_texts = [_norm_affil(str(a.get("text") or "")) for a in gold_affiliations]
    p_texts = [t for t in p_texts if t]
    g_texts = [t for t in g_texts if t]

    # Simple exact set F1 on normalized affiliation strings
    _, _, exact_f1 = _set_prf(set(p_texts), set(g_texts))

    # Advanced multiset token F1 across all affiliations in the paper
    p_toks = [tok for t in p_texts for tok in tokenize(t)]
    g_toks = [tok for t in g_texts for tok in tokenize(t)]
    tok_tp = sum((Counter(p_toks) & Counter(g_toks)).values())
    _, _, tok_f1 = _prf(tok_tp, len(p_toks), len(g_toks))

    # Fragmentation ratio (> 1.0 indicates splitting single affiliations into multiple rows)
    fragmentation_ratio = round(len(p_texts) / len(g_texts), 4) if g_texts else None

    # Bleed rate: predicted affiliation strings leaking emails or ORCIDs
    raw_p = [
        str(a.get("text") or "") for a in pred_affiliations if str(a.get("text") or "").strip()
    ]
    bleed_hits = sum(
        1 for raw in raw_p if _EMAIL_IN_TEXT_RE.search(raw) or _ORCID_IN_TEXT_RE.search(raw)
    )
    bleed_rate = round(bleed_hits / len(raw_p), 4) if raw_p else 0.0

    # Country & ROR set F1 (Schema v13 exports ``ror``; retain ``ror_id`` fallback for legacy gold)
    p_countries = {_norm_affil(str(a.get("country") or "")) for a in pred_affiliations} - {""}
    g_countries = {_norm_affil(str(a.get("country") or "")) for a in gold_affiliations} - {""}
    _, _, country_f1 = _set_prf(p_countries, g_countries)

    p_rors = {_norm_ror(a.get("ror") or a.get("ror_id")) for a in pred_affiliations} - {""}
    g_rors = {_norm_ror(a.get("ror") or a.get("ror_id")) for a in gold_affiliations} - {""}
    _, _, ror_f1 = _set_prf(p_rors, g_rors)

    # Author-affiliation linkage F1 over (normalized_family, normalized_affiliation) pairs
    pair_f1: float | None = None
    if pred_authors is not None and gold_authors is not None:
        p_pairs = _extract_author_affil_pairs(pred_affiliations, pred_authors)
        g_pairs = _extract_author_affil_pairs(gold_affiliations, gold_authors)
        _, _, pair_f1 = _set_prf(p_pairs, g_pairs)

    return {
        "n_pred_affiliations": len(p_texts),
        "n_gold_affiliations": len(g_texts),
        "affiliation_exact_f1": exact_f1,
        "affiliation_token_f1": tok_f1,
        "author_affil_pair_f1": pair_f1,
        "fragmentation_ratio": fragmentation_ratio,
        "bleed_rate": bleed_rate,
        "country_f1": country_f1,
        "ror_exact_f1": ror_f1,
    }

"""Score JATS and BITS imports against XML, separately from PDF extraction.

The answer key uses only XML and the evaluation package. The producer's schema,
validator and archive codec are exercised only on the exported prediction.
Compare occurrence counts within each paper, not the presence of a token
anywhere in a corpus. A valid xref target need not be the intended target.

Usage::

    uv run python -m evaluation.jats_import_metrics RAW PREDICTIONS report.json
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lxml import html

from evaluation.jats_metrics import _key_tables, _unwrap_oracle_root, parse_oracle_xml, xml_inputs
from evaluation.jats_text import heading_key, is_inside, local, norm, text

JATS_IMPORT_METRICS_VERSION = 1

_DOUBLE_RAISED_RE = re.compile(r"<sup>[^<]*[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻][^<]*</sup>")
_KNOWN_TAGS = """
article front journal-meta journal-id journal-title-group journal-title abbrev-journal-title
issn isbn publisher publisher-name publisher-loc article-meta article-id article-categories
subj-group subject title-group article-title subtitle alt-title contrib-group contrib
contrib-id name name-alternatives string-name surname given-names prefix suffix collab role
degrees email aff aff-alternatives institution institution-wrap institution-id addr-line city
state country postal-code phone fax author-notes corresp fn fn-group pub-date date year month
day season string-date volume issue fpage lpage elocation-id page-range history permissions
copyright-statement copyright-year copyright-holder license license-p license_ref free_to_read
self-uri related-article related-object abstract trans-abstract kwd-group kwd funding-group
award-group funding-source award-id funding-statement open-access counts fig-count table-count
equation-count ref-count page-count word-count custom-meta-group custom-meta meta-name
meta-value body sec title label p italic bold sup sub sc underline monospace named-content
styled-content break xref ext-link uri inline-formula disp-formula disp-formula-group
alternatives tex-math math mrow mi mn mo msup msub msubsup mfrac msqrt mroot mtext mspace
mtable mtr mtd mfenced mover munder munderover mstyle mpadded annotation annotation-xml fig
fig-group caption graphic inline-graphic media alt-text long-desc table-wrap table-wrap-group
table-wrap-foot table thead tbody tfoot tr th td colgroup col tgroup colspec spanspec row
entry entrytbl array list list-item def-list def-item term def boxed-text disp-quote attrib
statement preformat code speech speaker verse-group verse-line chem-struct-wrap chem-struct
supplementary-material inline-supplementary-material object-id floats-group back ack notes
app-group app glossary bio ref-list ref citation-alternatives element-citation mixed-citation
nlm-citation citation person-group etal source chapter-title data-title part-title trans-title
conf-name edition version series pub-id comment date-in-citation note sub-article response
front-stub book-part-wrapper book-meta book-part book-part-meta book-part-id book-id
book-title-group book-title named-book-part-body book book-body pmc-articleset OAI-PMH
"""
_KNOWN_JATS_ELEMENTS = frozenset(_KNOWN_TAGS.split())
_EXPLICIT_SEC_TYPE_TO_EXPORT: dict[str, str] = {
    "intro": "intro",
    "introduction": "intro",
    "background": "intro",
    "methods": "method",
    "methodology": "method",
    "materials methods": "method",
    "materials and methods": "method",
    "patients and methods": "method",
    "results": "results",
    "findings": "results",
    "discussion": "discussion",
    "conclusion": "discussion",
    "conclusions": "discussion",
    "data availability": "data_availability",
    "data access": "data_availability",
    "coi statement": "coi",
    "conflict of interest": "coi",
    "competing interest": "coi",
    "competing interests": "coi",
    "ethics": "ethics",
    "ethics statement": "ethics",
    "ethical approval": "ethics",
    "funding": "funding",
    "funding statement": "funding",
    "financial disclosure": "funding",
    "author contributions": "author_contributions",
    "acknowledgments": "acknowledgment",
    "acknowledgements": "acknowledgment",
    "subjects": "method",
    "results discussion": "results",
    "results and discussion": "results",
    "supplementary material": "endnote",
    "supporting information": "endnote",
    "declaration of interest": "coi",
    "conflict": "coi",
    "open data": "data_availability",
    "supported by": "funding",
    "con": "author_contributions",
    "contribution": "author_contributions",
    "contributions": "author_contributions",
    "disclosures": "coi",
    "disclosure": "coi",
    "coi": "coi",
    "conflicts of interest": "coi",
}


@dataclass(frozen=True)
class OracleSection:
    title_key: str
    parent_index: int | None
    level: int
    expected_type: str | None


def _oracle_title_text(title_el: Any) -> str:
    """Plain title text excluding inline ``<fn>`` bodies and footnote/corresp ``<xref>`` markers."""
    parts: list[str] = []

    def _walk(node: Any) -> None:
        if node.text:
            parts.append(node.text)
        for ch in node:
            tag = local(ch)
            if tag == "fn" or (
                tag == "xref"
                and (ch.get("ref-type") or "").strip().lower()
                in ("fn", "table-fn", "corresp", "author-notes")
            ):
                if ch.tail:
                    parts.append(ch.tail)
                continue
            _walk(ch)
            if ch.tail:
                parts.append(ch.tail)

    _walk(title_el)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _oracle_sections(article: Any) -> list[OracleSection]:
    """Extract expected XML ``<sec>`` hierarchy (title, parent title, level, explicit type)."""
    out: list[OracleSection] = []

    def _walk(node: Any, parent: int | None, depth: int) -> None:
        for child in node:
            tag = local(child)
            if tag in ("body", "named-book-part-body", "back", "app-group"):
                _walk(child, parent, depth)
            elif tag in ("sec", "app", "ack", "notes"):
                title = next((c for c in child if local(c) == "title"), None)
                label = heading_key(_oracle_title_text(title)) if title is not None else ""
                kind = _EXPLICIT_SEC_TYPE_TO_EXPORT.get(_type_key(child))
                if tag == "app":
                    kind = "appendix"
                elif tag == "ack":
                    kind = "acknowledgment"
                if label:
                    out.append(OracleSection(label, parent, min(depth, 6), kind))
                    _walk(child, len(out) - 1, depth + 1)
                else:
                    _walk(child, parent, depth)

    _walk(article, None, 1)
    return out


def _oracle_urls(article: Any) -> set[str]:
    urls: set[str] = set()
    for el in article.iter():
        tag = local(el)
        if tag not in ("ext-link", "uri"):
            continue
        if any(
            local(a) in ("ref-list", "permissions", "sub-article", "response")
            for a in el.iterancestors()
        ):
            continue
        href = (
            el.get("{http://www.w3.org/1999/xlink}href") or el.get("href") or text(el) or ""
        ).strip()
        if href.lower().startswith(("http://", "https://")):
            urls.add(href.rstrip(".,;)"))
    return urls


def _type_key(element: Any) -> str:
    attr = {"sec": "sec-type", "notes": "notes-type", "fn": "fn-type"}.get(local(element))
    return re.sub(r"[\s|_-]+", " ", element.get(attr, "").strip().lower()) if attr else ""


def _words(value: str) -> str:
    """Compare normalized prose, ignoring punctuation and layout around inline markup."""
    return "".join(c for c in unicodedata.normalize("NFKC", value) if c.isalnum())


def _oracle_abstract(article: Any, *, powers: bool = False) -> str:
    """Choose one main article abstract, ignoring floats, digest and summary material."""
    lang_attr = "{http://www.w3.org/XML/1998/namespace}lang"
    language = article.get(lang_attr, "").split("-")[0].lower()
    candidates: list[tuple[int, int, str]] = []
    for meta in article.iter("{*}article-meta", "{*}book-part-meta"):
        if is_inside(meta, frozenset({"sub-article", "response"})):
            continue
        for el in meta:
            if local(el) not in {"abstract", "trans-abstract"}:
                continue
            kind = el.get("abstract-type", "").casefold().strip()
            if kind not in {"", "standard", "main", "structured", "abstract"}:
                continue
            skip = {"fig", "table-wrap", "object-id", "disp-formula"}
            if powers:
                skip.add("xref")
            prose = text(el, skip=frozenset(skip), raised="^" if powers else " ")
            heading = next((text(c) for c in el if local(c) == "title"), "")
            prose = prose.removeprefix(heading).strip()
            if _words(prose):
                lang = el.get(lang_attr, "").split("-")[0].lower()
                rank = (
                    0
                    if language and language == lang
                    else 1
                    if not lang
                    else 2
                    if lang == "en"
                    else 3
                )
                candidates.append((int(local(el) == "trans-abstract"), rank, prose))
        break
    return min(candidates, key=lambda x: x[:2])[2] if candidates else ""


def _disclosures(article: Any, sections: list[Any], rows: list[Any]) -> tuple[int, int]:
    """Match explicit notes and author statements by their prose and section role."""
    parts: dict[int, list[str]] = {}
    for row in rows:
        parts.setdefault(row.get("section_id"), []).append(row.get("text") or "")
    available = Counter(
        (s.get("section_type"), _words(" ".join(parts.get(s["section_id"], [])))) for s in sections
    )
    asked: Counter[tuple[str, str]] = Counter()
    for el in article.iter("{*}notes", "{*}fn"):
        if is_inside(el, frozenset({"response", "sub-article", "table-wrap", "ref-list"})):
            continue
        if local(el) == "fn" and local(el.getparent()) not in {"author-notes", "fn-group"}:
            continue
        role = _EXPLICIT_SEC_TYPE_TO_EXPORT.get(_type_key(el))
        body = _words(text(el, skip=frozenset({"title", "label"})))
        if role and body:
            asked[role, body] += 1
    return asked.total(), (asked & available).total()


_TEN = re.compile(r"(?<![\d.])10\s*\^\s*([+-]?)\s*(\d{1,3})(?!\d)")


def _powers(value: str) -> Counter[tuple[str, str]]:
    return Counter(_TEN.findall(norm(value)))


def _power_counts(article: Any, rows: list[Any], tables: list[Any]) -> dict[str, int]:
    """Compare by sign and exponent, separately in prose and each table representation."""
    skipped = frozenset(
        {"ref-list", "table-wrap", "sub-article", "response", "xref", "supplementary-material"}
    )
    asked = _powers(
        " ¶ ".join(
            text(e, skip=skipped, raised="^")
            for e in article
            if local(e) in {"body", "named-book-part-body", "back", "floats-group"}
        )
        + " ¶ "
        + _oracle_abstract(article, powers=True)
    )
    given = _powers(" ¶ ".join(r.get("text") or "" for r in rows if r.get("kind") != "reference"))
    cells = _powers(
        " ¶ ".join(c.text for t in _key_tables(article) for g in t.grids for c in g.cells)
    )
    contents = _powers(
        " ¶ ".join(str(c) for t in tables for row in t.get("contents", []) for c in row)
    )
    markup = _powers(
        " ¶ ".join(text(html.fromstring(t["html"]), raised="^") for t in tables if t.get("html"))
    )
    out: dict[str, int] = {}
    for signed in (True, False):
        name = "signed" if signed else "unsigned"
        for area, expected, actual in (
            ("text", asked, given),
            ("contents", cells, contents),
            ("html", cells, markup),
        ):
            selected = Counter({k: v for k, v in expected.items() if bool(k[0]) == signed})
            out[f"{name}_{area}_asked"] = selected.total()
            out[f"{name}_{area}_right"] = (selected & actual).total()
    return out


def _reference_counts(article: Any, export: dict[str, Any]) -> dict[str, int]:
    """Count bibliography entries, printed rows and explicit DOI matches."""
    refs = [
        r
        for r in article.iter("{*}ref")
        if is_inside(r, frozenset({"ref-list"}))
        and not is_inside(r, frozenset({"sub-article", "response", "supplementary-material"}))
    ]
    dois = Counter(
        text(d).strip().lower()
        for ref in refs
        for d in ref.iter("{*}pub-id")
        if d.get("pub-id-type", "").lower() == "doi" and text(d).strip()
    )
    found = Counter((b.get("doi") or "").lower() for b in export.get("bib", []))
    return {
        "ref_elements": len(refs),
        "reference_rows": sum(r.get("kind") == "reference" for r in export.get("text", [])),
        "reference_doi_asked": dois.total(),
        "reference_doi_right": (dois & found).total(),
    }


def _license_links(article: Any) -> set[str]:
    links = set()
    for el in article.iter("{*}license", "{*}license_ref"):
        if is_inside(
            el,
            frozenset({"sub-article", "response", "supplementary-material", "fig", "table-wrap"}),
        ):
            continue
        href = (
            text(el)
            if local(el) == "license_ref"
            else el.get("{http://www.w3.org/1999/xlink}href", "")
        )
        if href.startswith(("http://", "https://")):
            links.add(href.strip().rstrip("/"))
    return links


def _ignored_element_counts(root: Any) -> Counter[str]:
    counts: Counter[str] = Counter()
    for el in root.iter():
        tag = local(el)
        if not tag or tag in _KNOWN_JATS_ELEMENTS:
            continue
        if text(el).strip():
            counts[tag] += 1
    return counts


def score_import_paper(
    xml_bytes: bytes, export: dict[str, Any], *, check_archive: bool = True
) -> dict[str, Any]:
    """Score one JATS/BITS export against its raw XML using an independent oracle."""
    from bibr.export.archive import iter_archive, write_archive_bytes
    from bibr.export.archive_codec import _match_canonical_table_html
    from bibr.export.models import PaperExport
    from bibr.export.validation import validate_export
    from bibr.utils.inline_markup import plain_text

    root = parse_oracle_xml(xml_bytes)
    article = _unwrap_oracle_root(root)

    # 1. Schema & export validation
    schema_ok = True
    schema_error: str | None = None
    try:
        PaperExport.model_validate(export, strict=True)
    except Exception as exc:  # noqa: BLE001
        schema_ok = False
        schema_error = str(exc)

    val_issues = validate_export(export)
    val_errors = [i.code for i in val_issues if i.severity == "error"]
    val_warnings = [i.code for i in val_issues if i.severity == "warning"]

    # 2. Section tree parent, level, and declared type preservation
    exp_sections = export.get("section") or []
    exp_by_key: dict[str, list[dict[str, Any]]] = {}
    for s in exp_sections:
        k = heading_key(s.get("header") or "")
        if k:
            exp_by_key.setdefault(k, []).append(s)

    oracle_secs = _oracle_sections(article)
    tree_asked = len(oracle_secs)
    tree_found = 0
    parent_right = 0
    declared_type_asked = 0
    declared_type_right = 0
    used_sids: set[int] = set()
    level_right = 0
    matched_ids: dict[int, int] = {}
    for idx, osec in enumerate(oracle_secs):
        cands = [
            s for s in exp_by_key.get(osec.title_key, ()) if s.get("section_id") not in used_sids
        ]
        if not cands:
            if osec.expected_type:
                declared_type_asked += 1
            continue
        matched = cands[0]
        used_sids.add(matched["section_id"])
        tree_found += 1
        matched_ids[idx] = matched["section_id"]
        parent_id = matched.get("parent_section_id")
        if osec.parent_index is None:
            parent_right += parent_id is None
        else:
            parent_right += parent_id == matched_ids.get(osec.parent_index, -1)
        level_right += matched.get("level") == osec.level
        if osec.expected_type:
            declared_type_asked += 1
            if matched.get("section_type") == osec.expected_type:
                declared_type_right += 1

    # 3. Abstract parity (scalar vs kind="abstract" rows & formatted text)
    source_abstract = _oracle_abstract(article)
    has_oracle_abstract = bool(source_abstract)
    meta = export.get("metadata") or {}
    meta_abstract = (meta.get("abstract") or "").strip()
    meta_abstract_fmt = meta.get("abstract_formatted")
    text_rows = export.get("text") or []
    abstract_rows = [r for r in text_rows if r.get("kind") == "abstract"]
    abstract_sections = [s for s in exp_sections if s.get("section_type") == "abstract"]
    joined_abs_rows = " ".join((r.get("text") or "").strip() for r in abstract_rows).strip()
    if has_oracle_abstract:
        abstract_row_parity = (
            len(abstract_sections) == 1
            and bool(meta_abstract)
            and meta_abstract == joined_abs_rows
            and all(
                r.get("section_id") == abstract_sections[0]["section_id"] for r in abstract_rows
            )
        )
    else:
        abstract_row_parity = not (abstract_sections or meta_abstract or abstract_rows)
    source_match = _words(source_abstract) == _words(meta_abstract)
    disclosure_asked, disclosure_right = _disclosures(article, exp_sections, text_rows)
    license_links = _license_links(article)
    abstract_fmt_parity = (
        True if not meta_abstract_fmt else (plain_text(meta_abstract_fmt) == meta_abstract)
    )

    # 4. Structured rows: stat[], url[], xref[]
    stats = export.get("stat") or []
    urls_exp = {
        (u.get("href") or "").strip().rstrip(".,;)")
        for u in (export.get("url") or [])
        if u.get("href")
    }
    oracle_urls = _oracle_urls(article)
    url_matched = len(oracle_urls & urls_exp)

    xrefs_exp = export.get("xref") or []
    text_by_id = {r.get("text_id"): (r.get("text") or "") for r in text_rows}
    valid_targets: dict[str, set[Any]] = {
        "bib": {b.get("bib_id") for b in (export.get("bib") or [])},
        "table": {t.get("table_id") for t in (export.get("table") or [])},
        "figure": {f.get("figure_id") for f in (export.get("figure") or [])},
        "footnote": {fn.get("footnote_id") for fn in (export.get("footnote") or [])},
        "supplement": {sp.get("supplement_id") for sp in (export.get("supplement") or [])},
        "equation": {eq.get("equation_id") for eq in (export.get("equation") or [])},
        "section": {sec.get("section_id") for sec in exp_sections},
    }
    xref_valid_targets = 0
    xref_exact_spans = 0
    for xr in xrefs_exp:
        tid = xr.get("text_id")
        if tid not in text_by_id:
            continue
        start, end = xr.get("start"), xr.get("end")
        if start is not None and end is not None:
            sent_txt = text_by_id[tid]
            if not (0 <= start < end <= len(sent_txt)):
                continue
            xref_exact_spans += sent_txt[start:end] == xr.get("contents")
        xtype = xr.get("xref_type")
        target_id = xr.get("target_id")
        if target_id is not None and xtype in valid_targets and target_id in valid_targets[xtype]:
            xref_valid_targets += 1

    # 5. Table HTML health & canonical dedup
    tables_exp = export.get("table") or []
    double_raised_tables = sum(
        1
        for t in tables_exp
        if isinstance(t.get("html"), str) and _DOUBLE_RAISED_RE.search(t["html"])
    )
    double_raised_text = sum(
        1
        for r in text_rows
        if isinstance(r.get("formatted"), str) and _DOUBLE_RAISED_RE.search(r["formatted"])
    )
    canonical_tables = sum(
        1
        for t in tables_exp
        if _match_canonical_table_html(t.get("html"), t.get("contents")) is not None
    )

    # 6. .bibr archive lossless round-trip & size metrics
    archive_info: dict[str, Any] = {}
    if check_archive:
        archive_bytes = write_archive_bytes([export], profile="full")
        with tempfile.TemporaryDirectory(prefix="bibr-eval-") as td:
            arch_path = Path(td) / "paper.bibr"
            arch_path.write_bytes(archive_bytes)
            restored = list(iter_archive(arch_path, verify=True))
        raw_json_bytes = len(json.dumps(export, ensure_ascii=False).encode("utf-8"))
        exact_roundtrip = len(restored) == 1 and restored[0] == export
        archive_info = {
            "exact_roundtrip": exact_roundtrip,
            "json_bytes": raw_json_bytes,
            "bibr_bytes": len(archive_bytes),
            "compression_ratio": round(raw_json_bytes / max(len(archive_bytes), 1), 2),
        }

    return {
        "schema_ok": schema_ok,
        "schema_error": schema_error,
        "input_format": (export.get("source") or {}).get("input_format"),
        "ocr_engine": (export.get("extraction") or {}).get("ocr"),
        "validation_errors": val_errors,
        "validation_warnings": val_warnings,
        "tree": {
            "asked": tree_asked,
            "found": tree_found,
            "parent_right": parent_right,
            "level_right": level_right,
            "disclosure_asked": disclosure_asked,
            "disclosure_right": disclosure_right,
            "declared_type_asked": declared_type_asked,
            "declared_type_right": declared_type_right,
        },
        "abstract": {
            "has_oracle_abstract": has_oracle_abstract,
            "section_count": len(abstract_sections),
            "row_count": len(abstract_rows),
            "row_parity": abstract_row_parity,
            "source_match": source_match,
            "correct": source_match and abstract_row_parity and abstract_fmt_parity,
            "formatted_parity": abstract_fmt_parity,
        },
        "powers": _power_counts(article, text_rows, tables_exp),
        "counts": {
            **_reference_counts(article, export),
            "stat": len(stats),
            "stat_exact_spans": sum(
                isinstance(s.get("start"), int)
                and isinstance(s.get("end"), int)
                and s["start"] < s["end"]
                and s.get("verbatim") == text_by_id.get(s.get("text_id"), "")[s["start"] : s["end"]]
                for s in stats
            ),
            "license_asked": int(bool(license_links)),
            "license_right": int((meta.get("license_url") or "").rstrip("/") in license_links),
            "xref_exact_spans": xref_exact_spans,
            "url_oracle": len(oracle_urls),
            "url_matched": url_matched,
            "url_exported": len(urls_exp),
            "xref_exported": len(xrefs_exp),
            "xref_valid_targets": xref_valid_targets,
            "bib": len(export.get("bib") or []),
            "table": len(tables_exp),
            "canonical_table_html": canonical_tables,
            "double_raised_text": double_raised_text,
            "double_raised_tables": double_raised_tables,
        },
        "publisher_fields": {
            "has_license": bool(meta.get("license")),
            "has_pmid": bool(meta.get("pmid")),
            "has_pmcid": bool(meta.get("pmcid")),
            "affiliations_structured": sum(
                1
                for a in (export.get("affiliation") or [])
                if a.get("institution") or a.get("city") or a.get("country") or a.get("ror")
            ),
            "funding_count": len(export.get("funding") or []),
            "supplement_count": len(export.get("supplement") or []),
            "subject_count": len(export.get("subject") or []),
            "contributor_count": len(export.get("contributor") or []),
            "review_count": len(export.get("review") or []),
        },
        "archive": archive_info,
        "ignored_elements": dict(_ignored_element_counts(root)),
    }


def summarise_import_scores(per_paper: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-paper import fidelity metrics and ignored-element histogram."""
    n = len(per_paper)
    if not n:
        return {"papers": 0}
    tree_asked = sum(p["tree"]["asked"] for p in per_paper.values())
    tree_found = sum(p["tree"]["found"] for p in per_paper.values())
    parent_right = sum(p["tree"]["parent_right"] for p in per_paper.values())
    dtype_asked = sum(p["tree"]["declared_type_asked"] for p in per_paper.values())
    dtype_right = sum(p["tree"]["declared_type_right"] for p in per_paper.values())
    url_oracle = sum(p["counts"]["url_oracle"] for p in per_paper.values())
    url_matched = sum(p["counts"]["url_matched"] for p in per_paper.values())
    xref_total = sum(p["counts"]["xref_exported"] for p in per_paper.values())
    xref_valid = sum(p["counts"]["xref_valid_targets"] for p in per_paper.values())
    ignored_hist: Counter[str] = Counter()
    for p in per_paper.values():
        ignored_hist.update(p.get("ignored_elements") or {})
    totals = {
        group: {
            name: sum(p[group][name] for p in per_paper.values())
            for name in next(iter(per_paper.values()))[group]
        }
        for group in ("tree", "counts", "powers")
    }
    return {
        "papers": n,
        "totals": totals,
        "abstract_correct": sum(p["abstract"]["correct"] for p in per_paper.values()),
        "abstract_asked": sum(p["abstract"]["has_oracle_abstract"] for p in per_paper.values()),
        "schema_pass_rate": sum(p["schema_ok"] for p in per_paper.values()) / n,
        "zero_validation_error_rate": sum(not p["validation_errors"] for p in per_paper.values())
        / n,
        "abstract_row_parity_rate": sum(p["abstract"]["row_parity"] for p in per_paper.values())
        / n,
        "abstract_fmt_parity_rate": sum(
            p["abstract"]["formatted_parity"] for p in per_paper.values()
        )
        / n,
        "tree_heading_recall": (tree_found / tree_asked) if tree_asked else 1.0,
        "tree_parent_accuracy": (parent_right / tree_asked) if tree_asked else None,
        "declared_sec_type_preservation": (dtype_right / dtype_asked) if dtype_asked else 1.0,
        "url_recall": (url_matched / url_oracle) if url_oracle else 1.0,
        "xref_target_validity": (xref_valid / xref_total) if xref_total else 1.0,
        "double_raised_violations": sum(
            p["counts"]["double_raised_text"] + p["counts"]["double_raised_tables"]
            for p in per_paper.values()
        ),
        "archive_exact_roundtrip_rate": (
            sum(bool(p["archive"].get("exact_roundtrip")) for p in per_paper.values()) / n
            if all(p["archive"] for p in per_paper.values())
            else None
        ),
        "ignored_elements_top20": ignored_hist.most_common(20),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score JATS/BITS XML import fidelity & .bibr health."
    )
    parser.add_argument("raw", type=Path, help="Folder with <id>/jats.xml or <id>.{xml,nxml,jats}")
    parser.add_argument("predictions", type=Path, help="Folder with <id>.json exports")
    parser.add_argument("output", type=Path, help="Output JSON report path")
    parser.add_argument("--ids", type=Path, help="Look up only these input basenames, one per line")
    parser.add_argument("--no-archive", action="store_true", help="Skip .bibr round-trip check")
    args = parser.parse_args(argv)

    xml_by_id = xml_inputs(args.raw, args.ids, flat=True)
    per_paper: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for pid, xml_path in sorted(xml_by_id.items()):
        pred_path = args.predictions / f"{pid}.json"
        if not xml_path.is_file() or not pred_path.is_file():
            missing.append(pid)
            continue
        export = json.loads(pred_path.read_text(encoding="utf-8"))
        per_paper[pid] = score_import_paper(
            xml_path.read_bytes(), export, check_archive=not args.no_archive
        )

    summary = summarise_import_scores(per_paper)
    report = {
        "metric_family": "jats_import",
        "jats_import_metrics_version": JATS_IMPORT_METRICS_VERSION,
        "missing": missing,
        "summary": summary,
        "per_paper": per_paper,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Scored {len(per_paper)} papers ({len(missing)} missing)")
    for k, v in summary.items():
        if k == "ignored_elements_top20":
            continue
        print(f"  {k}: {v:.1%}" if isinstance(v, float) else f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

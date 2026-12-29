"""Evaluation runner — compares bibr extraction results against ground truth.

Loads user-supplied gold exports, scores saved predictions or Paper objects,
and produces per-paper and aggregate metrics. No corpus is bundled.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import subprocess
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from bibr.batch.runner import RUN_INFO_FILENAME
from bibr.local.artifacts import chew_export_of
from bibr.validation import payload_validation
from evaluation.section_metrics import (
    BODY_SECTION_TYPES,
    SCORED_TYPES,
    SECTION_METRICS_VERSION,
    aggregate_by_type,
    build_drop_report_rows,
    score_section,
    tokenize,
    unigram_recall,
)
from evaluation.stats import cluster_bootstrap_ci
from evaluation.validation_metrics import (
    FLOORS,
    ReferenceMatchResult,
    _normalize_name,
    _normalize_nfkc_text,
    _strip_punctuation,
    abstract_ned,
    abstract_rouge_l,
    authors_exact_f1,
    authors_family_f1,
    authors_fullname_f1,
    doi_match,
    first_author_match,
    match_references,
    normalize_doi,
    paper_passes_floors,
    pass_rate,
    ref_field_scores,
    ref_matching_f1,
    references_count_exact,
    references_count_ratio,
    title_exact_norm,
    title_soft_match,
)

logger = logging.getLogger(__name__)

# Metric-definition version recorded in every scoring artifact. Re-score inputs
# before comparing results produced by different metric versions. Bump it only
# when a definition changes, together with docs/contributing/evaluation.md.
# v2: abstention-aware metrics and title containment for spaceless scripts.
# v3: bounded title containment, empty-gold DOI penalties, stricter author matching.
# v4: full-cohort pass rate; prediction abstracts come only from metadata.abstract
#     (info.abstract before schema 11, still read).
# v5: bibr batch's run_info.json is not a prediction; micro reference accuracy
#     counts a paper with no matched pair carrying the field as misses; section
#     tokens keep letters in every script, one per character for Han, kana and
#     Thai.
# v7: reference matching reads the first author's name words instead of the first
#     word of the printed author string, and matches on year, volume and first
#     page, so a reference list printed without titles is matched.
# v8: NFKC + diacritic-normalized title/abstract metrics and Unicode/CJK ROUGE-L;
#     strict authors_fullname_f1 token-coverage guard (no truncated/glued names);
#     canonical DOI normalization aligned with bibr.utils.text; deterministic
#     tie-breaking + whole-word unstructured matching in match_references;
#     precision-guarded ref_author_acc, case-insensitive ref_volume_acc,
#     abbreviated end-page ref_pages_acc, plus ref_doi_precision/ref_author_f1/
#     ref_author_recall; normalized symmetric affiliation_sim with (family, given)
#     pairing, normalized ORCID/corresponding checks, author-attributed email/ORCID
#     F1; filename-first 1-to-1 gold join; unsectioned text in layout_recall and
#     appendix in BODY_SECTION_TYPES; simple explanatory summary companions and
#     full gold/prediction provenance.
# v9: Phase 0 evaluator and uncertainty hardening: cluster_bootstrap_ci returns
#     None / insufficient_clusters whenever n_clusters < 2 (both continuous and
#     binary); table_metrics v3 adds full-cohort missing_pred accounting,
#     atomic-token/non-shape-only table matching, and explicit end-to-end
#     teds_e2e/teds_e2e_macro alongside matched teds; jats_metrics v2 scopes
#     picture/unheaded exclusions per table/grid, preserves comparators and
#     table-owned powers, parses European decimal commas without string-wide
#     locale bleed, and scores statement/body precision with XML-printed
#     exemptions; aspect_metrics scores furniture URL drops.
# Reading schema 11 and 12 exports changed no definition. There is no v6 here:
# the 0.5.0 changelog's metrics_version=6 was a counter shared with scorers that
# are not in this repository, and the number is skipped to keep the two apart.
METRICS_VERSION = 9

# Suffix for the shadow columns holding a metric's value *before* an abstention
# suppressed it (see _apply_abstentions). Never emitted in ``per_paper`` — they
# exist only to compute the ``mean_incl_abstained`` companion.
_PREABSTENTION_SUFFIX = "__preabstention"

_BIBR_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Artifact provenance
# ---------------------------------------------------------------------------


def bibr_commit(repo_root: Path = _BIBR_REPO_ROOT) -> str | None:
    """HEAD of the bibr checkout doing the scoring, or None if unknowable.

    Without it an artifact cannot be tied to a build, and a re-score of an old
    prediction snapshot is indistinguishable from a fresh run.
    """
    try:
        proc = subprocess.run(  # noqa: S603
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = proc.stdout.strip()
    return commit if proc.returncode == 0 and commit else None


def bibr_dirty(repo_root: Path = _BIBR_REPO_ROOT) -> bool | None:
    """Whether the scoring checkout has uncommitted changes, None if unknowable.

    ``bibr_commit`` alone cannot tell a re-score from a patched worktree apart:
    uncommitted metric fixes in worktrees are routine here, and they stamp the
    same commit as unpatched code. Tracked-file status only — untracked files
    cannot change scoring.
    """
    try:
        proc = subprocess.run(  # noqa: S603
            [  # noqa: S607
                "git",
                "-C",
                str(repo_root),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return bool(proc.stdout.strip())


def eval_code_sha256(repo_root: Path = _BIBR_REPO_ROOT) -> str | None:
    """Stable digest over the metric definitions doing the scoring.

    Hashes ``filename -> sha256(content)`` for ``evaluation/*.py`` in sorted
    order, so two artifacts scored from different worktree states compare
    unequal even when they stamp the same commit.
    """
    digest = hashlib.sha256()
    try:
        paths = sorted((repo_root / "evaluation").glob("*.py"))
    except OSError:
        return None
    if not paths:
        return None
    for path in paths:
        try:
            content = path.read_bytes()
        except OSError:
            return None
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(content).hexdigest().encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


# JSON files a prediction directory can hold that are not paper exports. The
# out dir of bibr batch holds its run record next to the exports (its other
# sidecars, outcomes.jsonl and runs.jsonl, do not match *.json). Scoring one would
# add a phantom unmatched prediction, and its per-run timestamps would change the
# predictions digest when no export changed.
NON_EXPORT_JSON_NAMES = frozenset({RUN_INFO_FILENAME, "validation_report.json"})


def _scored_prediction_paths(json_dir: Path, ids: set[str] | None = None) -> list[Path]:
    """The prediction files ``evaluate_json_exports`` would actually read."""
    return [
        p
        for p in sorted(json_dir.glob("*.json"))
        if p.name not in NON_EXPORT_JSON_NAMES
        and (ids is None or p.stem in ids)
        and chew_export_of(p) is None
    ]


def predictions_tree_sha256(json_dir: Path, ids: set[str] | None = None) -> str:
    """Stable digest over the prediction files actually scored.

    Hashes ``filename -> sha256(content)`` for the sorted file list, so two
    artifacts can be compared for input identity without shipping the inputs.
    """
    digest = hashlib.sha256()
    for path in _scored_prediction_paths(json_dir, ids):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def gold_tree_sha256(gold_dirs: Iterable[Path], *, pattern: str = "*.json") -> str | None:
    """Stable digest over gold files across ``gold_dirs``, or None if none exist."""
    entries: list[tuple[str, Path]] = []
    for raw_dir in gold_dirs:
        gold_dir = Path(raw_dir)
        if not gold_dir.is_dir():
            continue
        for path in sorted(gold_dir.glob(pattern)):
            if path.name.startswith("_"):
                continue
            entries.append((f"{gold_dir.name}/{path.name}", path))
    if not entries:
        return None
    entries.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    for key, path in entries:
        try:
            content = path.read_bytes()
        except OSError:
            return None
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(content).hexdigest().encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def expected_ids_sha256(expected_ids: Iterable[str] | None) -> str | None:
    """Stable digest over a sorted cohort ID list."""
    if expected_ids is None:
        return None
    normalized = sorted({str(item) for item in expected_ids})
    digest = hashlib.sha256()
    for item in normalized:
        digest.update(item.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _provenance_text(value: object) -> str:
    """Skip missing and malformed labels instead of counting their JSON representations."""
    return value.strip() if isinstance(value, str) else ""


def _engine_label(extraction: dict, engine: str, key: str) -> str:
    """Read the recorded engine, falling back to legacy settings only for absent blocks."""
    if engine in extraction:
        # A null engine means this run used none, even if a model was configured.
        block = extraction[engine]
    else:
        block = extraction.get("settings")
        key = f"{engine}_{key}"
    return _provenance_text(block.get(key)) if isinstance(block, dict) else ""


def _provenance_codes(rows: object) -> list[str]:
    if not isinstance(rows, list):
        return []
    return [
        code
        for row in rows
        if isinstance(row, dict) and (code := _provenance_text(row.get("code")))
    ]


def summarize_prediction_provenance(json_dir: Path, ids: set[str] | None = None) -> dict[str, Any]:
    """Aggregate runtime/producer/warning provenance from scored prediction exports.

    Each paper contributes at most one OCR backend, core LLM and state for
    each named field. Multiple producers, build SHAs or pipeline modes set
    ``mixed_run``.
    """
    producers: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    ocr_backends: Counter[str] = Counter()
    llm_models: Counter[str] = Counter()
    warnings_by_code: Counter[str] = Counter()
    validation_issues: Counter[str] = Counter()
    field_states: dict[str, Counter[str]] = {}
    papers_with_val_warnings = 0
    papers_read = 0

    for path in _scored_prediction_paths(json_dir, ids):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        papers_read += 1
        ext = data.get("extraction")
        if not isinstance(ext, dict):
            ext = {}

        producer = ext.get("producer")
        if isinstance(producer, dict):
            name = _provenance_text(producer.get("name")) or "unknown"
            ver = _provenance_text(producer.get("version"))
            sha = _provenance_text(producer.get("build_sha")) or _provenance_text(
                producer.get("commit")
            )
            producers[f"{name}:{ver}:{sha}".rstrip(":")] += 1
        elif label := _provenance_text(producer):
            producers[label] += 1

        settings = ext.get("settings")
        if isinstance(settings, dict) and (mode := _provenance_text(settings.get("mode"))):
            modes[mode] += 1
        if backend := _engine_label(ext, "ocr", "backend"):
            ocr_backends[backend] += 1
        if model := _engine_label(ext, "llm", "model"):
            llm_models[model] += 1

        fields = ext.get("fields")
        if isinstance(fields, dict):
            for name, record in fields.items():
                if isinstance(record, dict):
                    record = record.get("state", record.get("status"))
                if state := _provenance_text(record):
                    field_states.setdefault(name, Counter())[state] += 1

        warnings_by_code.update(_provenance_codes(ext.get("warnings")))
        issues = (payload_validation(data) or {}).get("issues")
        if isinstance(issues, list) and issues:
            # A legacy issue can lack a code and still count toward the paper rate.
            papers_with_val_warnings += 1
            validation_issues.update(_provenance_codes(issues))

    mixed_run = len(producers) > 1 or len(modes) > 1
    return {
        "papers_inspected": papers_read,
        "producers": dict(producers),
        "modes": dict(modes),
        "ocr_backends": dict(ocr_backends),
        "llm_models": dict(llm_models),
        "mixed_run": mixed_run,
        "warnings_by_code": dict(warnings_by_code),
        "validation_issues_by_code": dict(validation_issues),
        "papers_with_val_warnings": papers_with_val_warnings,
        "val_warning_rate": (
            round(papers_with_val_warnings / papers_read, 4) if papers_read else None
        ),
        "field_states": {k: dict(v) for k, v in sorted(field_states.items())},
    }


def load_expected_ids(spec: str, registry_path: Path | None = None) -> set[str]:
    """Resolve ``--expected-ids`` to the set of paper ids the run should cover.

    ``spec`` is a JSON file (a list of ids, or an object with a ``members``/``ids``
    list). A named ``set_id`` also works when ``registry_path`` is supplied.
    """
    path = Path(spec).expanduser()
    if path.is_file():
        payload = json.loads(path.read_text())
        members = payload if isinstance(payload, list) else None
        if members is None:
            members = payload.get("members") or payload.get("ids")
        if not isinstance(members, list):
            raise ValueError(f"{path} does not contain a list of ids (or a 'members' list)")
        return {str(m) for m in members}

    if registry_path is None:
        raise ValueError(
            f"--expected-ids {spec!r} is not an existing JSON file. "
            "Provide a file of paper IDs or pass --evaluation-sets for a named set."
        )
    registry = Path(registry_path)
    if not registry.is_file():
        raise ValueError(
            f"--expected-ids {spec!r} is neither an existing file nor resolvable: "
            f"evaluation-set registry not found at {registry}"
        )
    sets = json.loads(registry.read_text()).get("sets") or []
    for entry in sets:
        if entry.get("set_id") == spec:
            return {str(m) for m in entry.get("members") or []}
    known = ", ".join(sorted(str(e.get("set_id")) for e in sets))
    raise ValueError(f"Unknown evaluation set {spec!r}; {registry} defines: {known}")


# ---------------------------------------------------------------------------
# Ground truth loading
# ---------------------------------------------------------------------------


def load_ground_truth_gold(
    gold_dirs: list[Path] | tuple[Path, ...],
) -> pd.DataFrame:
    """Load independently prepared gold in bibr JSON format.

    Each ``gold_dir`` holds one paper per ``*.json`` file (with optional
    ``_manifest.json`` summaries that are skipped). Each JSON is treated as
    the source of truth for that paper; callers must prepare it independently
    of the predictions being scored.

    Returns a DataFrame with columns: doi, doi_printed, file_name, title,
    title_alternatives, authors, keywords, abstract, reference_count,
    references.
    """
    gold_dirs = [Path(d) for d in gold_dirs]
    existing = [d for d in gold_dirs if d.exists()]
    if not existing:
        raise FileNotFoundError(
            "No gold ground-truth dirs found. Pass --gold-dirs with your independently "
            "prepared gold exports. See docs/contributing/evaluation.md. "
            f"Looked for: {[str(d) for d in gold_dirs]}"
        )

    rows: list[dict] = []
    for gold_dir in gold_dirs:
        gold_dir = Path(gold_dir)
        if not gold_dir.exists():
            logger.warning("Gold dir not found, skipping: %s", gold_dir)
            continue
        for json_path in sorted(gold_dir.glob("*.json")):
            if json_path.name.startswith("_"):
                continue
            try:
                with open(json_path) as f:
                    data = json.load(f)
            except json.JSONDecodeError as e:
                logger.warning("Failed to parse gold JSON %s: %s", json_path, e)
                continue

            extracted = extract_comparable_from_json(data, is_gold=True)
            for author, row in zip(extracted["authors"], data.get("author", []), strict=True):
                author["name_alternatives"] = row.get("name_alternatives") or []
            info = data.get("metadata") or data.get("info") or {}
            # Use canonical DOI and PDF filename from the gold record itself.
            # `doi` (paper_id fallback) is the JOIN KEY; `doi_printed` is what
            # the page actually shows and is what doi_match scores against —
            # a paper that prints no DOI must be excluded, not penalized.
            doi = info.get("doi") or data.get("paper_id", "") or extracted.get("doi", "")
            file_name = (
                (data.get("source") or {}).get("file_name")
                or info.get("file_name")
                or json_path.stem
            )
            rows.append(
                {
                    "doi": doi,
                    "doi_printed": info.get("doi") or "",
                    "file_name": file_name,
                    "title": extracted.get("title", ""),
                    "title_alternatives": info.get("title_alternatives") or [],
                    "authors": extracted.get("authors", []),
                    "keywords": extracted.get("keywords", []),
                    "abstract": extracted.get("abstract", ""),
                    "reference_count": extracted.get("reference_count", 0),
                    "references": extracted.get("references", []),
                }
            )

    if not rows:
        logger.warning("Gold loader produced 0 rows from dirs: %s", list(gold_dirs))

    return pd.DataFrame(rows)


def _author_affiliation(data: dict, author: dict) -> str:
    """One author's affiliation string, from any export version.

    Gold records and exports up to v11 carry ``author[].affiliation`` (the
    byline components joined by "; "). v12 dropped it in favour of the
    ``affiliation[]`` table; joining the author's rows in table order rebuilds
    the same string.
    """
    if "affiliation" in author:
        return author.get("affiliation") or ""
    author_id = author.get("author_id")
    return "; ".join(
        row.get("text") or ""
        for row in data.get("affiliation") or []
        if isinstance(row, dict) and author_id in (row.get("author_ids") or [])
    )


def _abstract_from_sections(data: dict) -> str:
    """Join the text rows of every ABSTRACT-typed section, in export order.

    The gold-only half of the D2 split (see extract_comparable_from_json). Kept
    byte-identical to the fallback that used to run for both sides so the gold
    abstract — and therefore every historical abstract_rouge_l — is unchanged.
    """
    abstract_section_ids = {
        s["section_id"]
        for s in data.get("section", [])
        if (s.get("section_type") or "").lower() == "abstract"
    }
    if not abstract_section_ids:
        return ""
    return " ".join(
        t["text"] for t in data.get("text", []) if t.get("section_id") in abstract_section_ids
    )


# ---------------------------------------------------------------------------
# Paper field extraction
# ---------------------------------------------------------------------------


def extract_comparable(paper) -> dict:
    """Extract comparable fields from a Paper object.

    Args:
        paper: A bibr.paper.Paper instance.

    Returns:
        Dict matching ``extract_comparable_from_json`` shape: title, doi,
        authors, keywords, abstract, reference_count, references, file_name,
        abstained.
    """
    from bibr.paper_contents import CanonicalSection

    metadata = paper.metadata
    contents = paper.contents

    # Prefer metadata.abstract (same contract consumers read in JSON exports),
    # falling back to ABSTRACT sections only if unset on an in-memory Paper.
    abstract = (getattr(metadata, "abstract", None) or "") if metadata else ""
    if not abstract and contents:
        abstract_section_ids = {
            s.section_id for s in contents.sections if s.section_type == CanonicalSection.ABSTRACT
        }
        if abstract_section_ids:
            abstract_sents = [
                sent.text for sent in contents.sentences if sent.section_id in abstract_section_ids
            ]
            abstract = " ".join(abstract_sents)

    refs = []
    if metadata:
        for r in metadata.references:
            ref_dict: dict[str, Any] = {}
            if getattr(r, "title", None):
                ref_dict["title"] = r.title
            if getattr(r, "doi", None):
                ref_dict["doi"] = r.doi
            raw_authors = getattr(r, "authors", None)
            if isinstance(raw_authors, str) and raw_authors:
                ref_dict["author"] = raw_authors
                ref_dict["authors"] = raw_authors
            elif isinstance(raw_authors, list) and raw_authors:
                first = raw_authors[0]
                ref_dict["author"] = (
                    first.get("family", "")
                    if isinstance(first, dict)
                    else getattr(first, "family", str(first))
                )
                ref_dict["authors_list"] = [
                    a.get("family", "") if isinstance(a, dict) else getattr(a, "family", str(a))
                    for a in raw_authors
                ]
            if getattr(r, "year", None):
                ref_dict["year"] = str(r.year)
            if getattr(r, "container", None):
                ref_dict["container"] = r.container
            if getattr(r, "volume", None):
                ref_dict["volume"] = str(r.volume)
            if getattr(r, "first_page", None):
                ref_dict["first_page"] = str(r.first_page)
            if getattr(r, "last_page", None):
                ref_dict["last_page"] = str(r.last_page)
            refs.append(ref_dict)

    input_file = getattr(paper, "input_file", None)
    file_name = (
        getattr(input_file, "file_name", None)
        or getattr(paper, "file_name", None)
        or getattr(metadata, "file_name", None)
        or getattr(paper, "paper_id", None)
        or ""
    )
    issues: list[Any] = list(getattr(paper, "validation_issues", None) or [])
    validation_obj = getattr(paper, "validation", None)
    legacy_issues = getattr(validation_obj, "issues", None) or []
    if legacy_issues:
        issues.extend(legacy_issues)
    abstained = any(
        getattr(issue, "blocking", False)
        and getattr(issue, "code", None) in FRONT_MATTER_ABSTENTION_CODES
        for issue in issues
    )

    return {
        "title": metadata.title if metadata else "",
        "doi": metadata.doi if metadata else "",
        "authors": [
            {
                "family": a.family or getattr(a, "literal", None) or "",
                "given": a.given or "",
                "affiliation": a.affiliation or "",
                "email": a.email or "",
                "orcid": a.orcid or "",
                "corresponding": bool(a.corresponding),
            }
            for a in (metadata.authors if metadata else [])
        ],
        "keywords": list(metadata.keywords) if metadata else [],
        "abstract": abstract,
        "reference_count": len(metadata.references) if metadata else 0,
        "references": refs,
        "file_name": file_name,
        "abstained": abstained,
    }


def extract_all_text_from_json(data: dict) -> str:
    """Concatenate EVERY non-empty row in ``text[]``, including unsectioned text.

    Used by ``layout_recall`` so text bibr emitted without a ``section_id``
    is still credited to layout recovery rather than silently dropped.
    """
    return "\n".join(txt for t in data.get("text", []) if (txt := t.get("text") or ""))


def extract_sections_from_json(data: dict) -> dict[str, str]:
    """Concatenate a prediction's text[] by canonical section_type.

    Mirrors how the artifact groups the reference, so the two are comparable."""
    type_by_sid = {
        s.get("section_id"): (s.get("section_type") or "").lower() for s in data.get("section", [])
    }
    # Since 12.0 captions and footnotes have no section; group them by what
    # points at them, as their own sections were typed before.
    type_by_text_id = {
        row.get("text_id"): kind
        for kind in ("figure", "table", "footnote")
        for row in data.get(kind) or []
        if isinstance(row, dict) and row.get("text_id") is not None
    }
    by_type: dict[str, list[str]] = {}
    for t in data.get("text", []):
        st = type_by_sid.get(t.get("section_id")) or type_by_text_id.get(t.get("text_id"))
        if not st:
            continue
        txt = t.get("text") or ""
        if txt:
            by_type.setdefault(st, []).append(txt)
    return {st: "\n".join(chunks) for st, chunks in by_type.items()}


def extract_comparable_from_json(data: dict, *, is_gold: bool = False) -> dict:
    """Extract comparable fields from a bibr JSON export (current or legacy schema).

    Args:
        data: Parsed JSON export dict with top-level keys: metadata
              (``info`` before schema 11), author, text, section, bib, etc.
        is_gold: True when ``data`` is a gold record rather than a prediction.
            Only the abstract differs; see below.

    Returns:
        Dict with keys: title, doi, authors (full dicts with family, given,
        affiliation, email, orcid, corresponding), keywords, abstract,
        reference_count, references, file_name, abstained.
    """
    info = data.get("metadata") or data.get("info") or {}

    # Score the abstract consumers receive in metadata.abstract. Reconstructing an
    # empty prediction from sections would conceal a missing exported field.
    # Gold may instead store its independently prepared abstract as section text.
    if is_gold:
        abstract = info.get("abstract") or _abstract_from_sections(data)
    else:
        abstract = info.get("abstract") or ""

    # Extract individual reference details (raw extraction only; enrichment
    # is never extraction ground truth).
    refs = []
    for bib in data.get("bib", []):
        ref_dict: dict = {}
        if bib.get("title"):
            ref_dict["title"] = bib["title"]
        if bib.get("doi"):
            ref_dict["doi"] = bib["doi"]
        if bib.get("authors"):
            authors_val = bib["authors"]
            if isinstance(authors_val, str):
                ref_dict["author"] = authors_val
                ref_dict["authors"] = authors_val
            elif isinstance(authors_val, list) and authors_val:
                first = authors_val[0]
                ref_dict["author"] = (
                    first.get("family", "") if isinstance(first, dict) else str(first)
                )
                ref_dict["authors_list"] = [
                    a.get("family", "") if isinstance(a, dict) else str(a) for a in authors_val
                ]
        if bib.get("year") or bib.get("publication_year"):
            ref_dict["year"] = str(bib.get("year") or bib["publication_year"])
        if bib.get("container"):
            ref_dict["container"] = bib["container"]
        if bib.get("volume"):
            ref_dict["volume"] = str(bib["volume"])
        if bib.get("first_page"):
            ref_dict["first_page"] = str(bib["first_page"])
        if bib.get("last_page"):
            ref_dict["last_page"] = str(bib["last_page"])
        if is_gold and bib.get("unstructured"):
            # A gold reference may carry the printed citation string for a
            # reference its source does not break into fields.
            ref_dict["unstructured"] = str(bib["unstructured"])
        refs.append(ref_dict)

    return {
        "title": info.get("title", ""),
        "doi": info.get("doi", ""),
        "authors": [
            {
                # A group author's whole name is ``literal`` (12.0 and later).
                "family": a.get("family") or a.get("literal") or "",
                "given": a.get("given") or "",
                "affiliation": _author_affiliation(data, a),
                "email": a.get("email") or "",
                "orcid": a.get("orcid") or "",
                "corresponding": bool(a.get("corresponding")),
            }
            for a in data.get("author", [])
        ],
        "keywords": [k for k in (info.get("keywords") or []) if isinstance(k, str)],
        "abstract": abstract,
        "reference_count": len(data.get("bib", [])),
        "references": refs,
        # PDF basename — primary match key so a hallucinated DOI cannot join a
        # prediction onto another paper's gold record.
        "file_name": (data.get("source") or {}).get("file_name")
        or info.get("file_name")
        or data.get("paper_id", ""),
        "abstained": _front_matter_abstained(data),
    }


# Blocking validation codes meaning "the pipeline declined to assert front-matter
# metadata", not "the pipeline got it wrong" — resolve_front_matter() abstains
# rather than guess when it cannot select one record uniquely and safely. The
# per-metric means still exclude the fields an abstention suppresses (a refusal
# carries no evidence about title/author quality), with the penalized companion
# reported as `<metric>.mean_incl_abstained` — see _apply_abstentions.
#
# The PAPER-LEVEL pass_rate does NOT get that exemption any more. A consumer of an
# abstaining record receives a byte-empty PaperMetadata, which is a failed paper
# whatever the pipeline's reason for it was.
#
FRONT_MATTER_ABSTENTION_CODES = frozenset({"VAL_METADATA_MULTI_ITEM"})

# The fields resolve_front_matter() suppresses when it abstains. Deliberately
# EXCLUDES doi_match (info.doi survives abstention via the separate
# extract/doi_identity path, so it stays honestly scored) and every ref_* metric
# (references are extracted independently of front matter).
ABSTENTION_SUPPRESSED_COLS = [
    "title_soft",
    "title_exact_norm",
    "abstract_rouge_l",
    "abstract_ned",
    "authors_fullname_f1",
    "authors_exact_f1",
    "authors_f1",
    "first_author",
    "keywords_f1",
    "affiliation_sim",
    "affiliation_exact_rate",
    "email_f1",
    "email_attributed_f1",
    "orcid_f1",
    "orcid_attributed_f1",
    "corresponding_acc",
]


def _front_matter_abstained(data: dict) -> bool:
    """True iff the export carries a blocking front-matter abstention issue."""
    issues = (payload_validation(data) or {}).get("issues") or []
    return any(
        issue.get("blocking") and issue.get("code") in FRONT_MATTER_ABSTENTION_CODES
        for issue in issues
        if isinstance(issue, dict)
    )


# ---------------------------------------------------------------------------
# Section-text recall (benchmark for layout-dropped section text)
# ---------------------------------------------------------------------------


def load_section_gold(section_gold_dirs: list[Path]) -> dict[str, dict]:
    """Load every ``*.sectiongold.json`` artifact, keyed by paper_id."""
    out: dict[str, dict] = {}
    for d in section_gold_dirs:
        d = Path(d)
        if not d.exists():
            logger.warning("Section-gold dir not found, skipping: %s", d)
            continue
        for p in sorted(d.glob("*.sectiongold.json")):
            try:
                data = json.loads(p.read_text())
            except json.JSONDecodeError as e:
                logger.warning("Failed to parse section-gold %s: %s", p, e)
                continue
            pid = data.get("paper_id")
            if not pid:
                logger.warning("Section-gold missing paper_id, skipping: %s", p)
                continue
            out[pid] = data
    return out


def score_paper_sections(
    pred_sections: dict[str, str],
    artifact: dict,
    *,
    all_pred_text: str | None = None,
) -> list[dict]:
    """Score one paper: a row per SCORED_TYPE present (and anchored) in the
    artifact, plus a type-agnostic '_total_body' row (the layout-drop alarm).

    Pass ``all_pred_text`` (from ``extract_all_text_from_json``) so
    ``layout_recall`` credits every emitted text row, including unsectioned
    rows. When omitted, ``layout_recall`` concatenates ``pred_sections.values()``.
    """
    paper_id = artifact["paper_id"]
    ref_sections = artifact.get("sections", {})
    rows: list[dict] = []

    for st in SCORED_TYPES:
        ref = ref_sections.get(st)
        if not ref or ref.get("provenance") == "unanchored":
            continue
        sc = score_section(pred_sections.get(st, ""), ref.get("text", ""))
        rows.append({"paper_id": paper_id, "section_type": st, "pages": ref.get("pages", []), **sc})

    ref_total = "\n".join(
        info.get("text", "")
        for st, info in ref_sections.items()
        if st in BODY_SECTION_TYPES and info.get("provenance") != "unanchored"
    )
    ref_total_tokens = tokenize(ref_total)
    if ref_total_tokens:
        pred_total = "\n".join(v for st, v in pred_sections.items() if st in BODY_SECTION_TYPES)
        sc = score_section(pred_total, ref_total)
        # layout_recall ignores bibr's section labels: recall of the reference body
        # against ALL of bibr's emitted text (including unsectioned rows).
        all_pred = all_pred_text if all_pred_text is not None else "\n".join(pred_sections.values())
        layout_recall = unigram_recall(tokenize(all_pred), ref_total_tokens)
        rows.append(
            {
                "paper_id": paper_id,
                "section_type": "_total_body",
                "pages": [],
                **sc,
                "layout_recall": layout_recall,
            }
        )

    return rows


def evaluate_sections(
    results_dir: Path,
    section_gold_dirs: list[Path],
    ids: set[str] | None = None,
) -> tuple[dict, list[dict], dict]:
    """Join predictions (``<results_dir>/<paper_id>.json``) to section-gold
    artifacts by paper_id; return (per_type_summary, drop_rows, coverage)."""
    gold = load_section_gold(section_gold_dirs)
    scoped_gold = {pid: art for pid, art in gold.items() if pid in ids} if ids is not None else gold
    per_paper_rows: list[dict] = []
    n_scored = 0
    missing_pred: list[str] = []
    # Consistent default: text_layer_usable defaults to True when omitted.
    usable = sum(1 for a in scoped_gold.values() if a.get("text_layer_usable", True))
    unanchored = sum(len(a.get("unanchored", [])) for a in scoped_gold.values())

    for paper_id, artifact in scoped_gold.items():
        if not artifact.get("text_layer_usable", True):
            continue
        pred_path = Path(results_dir) / f"{paper_id}.json"
        if not pred_path.exists():
            logger.warning("Missing prediction for %s: %s", paper_id, pred_path)
            missing_pred.append(paper_id)
            continue
        try:
            data = json.loads(pred_path.read_text())
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse prediction %s: %s", pred_path, e)
            missing_pred.append(paper_id)
            continue
        per_paper_rows.extend(
            score_paper_sections(
                extract_sections_from_json(data),
                artifact,
                all_pred_text=extract_all_text_from_json(data),
            )
        )
        n_scored += 1

    per_type = aggregate_by_type(per_paper_rows)
    drop_rows = build_drop_report_rows(per_paper_rows)
    coverage = {
        "papers_with_artifact": len(scoped_gold),
        "usable_text_layer": usable,
        "scored": n_scored,
        "missing_prediction": missing_pred,
        "unanchored_sections": unanchored,
    }
    return per_type, drop_rows, coverage


def print_section_summary(per_type: dict, coverage: dict) -> None:
    """Print per-type means (recall/shingle/precision/rouge/ned) + presence,
    with the type-agnostic _total_body row last (the layout-drop alarm)."""
    print(
        f"\nSection-Text Recall ({coverage['scored']} papers scored, "
        f"{coverage['usable_text_layer']} usable text layers, "
        f"{coverage['unanchored_sections']} unanchored ref sections, "
        f"{len(coverage['missing_prediction'])} missing predictions)"
    )
    print("=" * 92)
    header = (
        f"{'type':<14}{'uni_rec':>9}{'shingle':>9}{'precis':>9}"
        f"{'rouge_l':>9}{'ned':>9}{'layout':>9}{'present':>9}{'N':>6}"
    )
    print(header)
    print("-" * 92)
    print("(layout = recall vs ALL bibr text, ignoring section labels: pure layout-drop)")

    def row(stype: str) -> None:
        s = per_type[stype]

        def m(k: str) -> str:
            v = s[k]["mean"] if isinstance(s.get(k), dict) else s.get(k)
            return f"{v:>9.3f}" if v is not None else f"{'—':>9}"

        pr = s.get("presence_rate")
        pr_s = f"{pr:>9.3f}" if pr is not None else f"{'—':>9}"
        print(
            f"{stype:<14}{m('unigram_recall')}{m('shingle_recall')}{m('unigram_precision')}"
            f"{m('rouge_l')}{m('ned')}{m('layout_recall')}{pr_s}{s['n_papers']:>6}"
        )

    for stype in SCORED_TYPES:
        if stype in per_type:
            row(stype)
    if "_total_body" in per_type:
        print("-" * 92)
        row("_total_body")
    print("=" * 92)
    if coverage["missing_prediction"]:
        print(
            f"Missing predictions for {len(coverage['missing_prediction'])} papers "
            f"(first few): {coverage['missing_prediction'][:5]}"
        )


def save_section_results(
    per_type: dict,
    drop_rows: list[dict],
    coverage: dict,
    output_path: Path,
    *,
    predictions_dir: Path | None = None,
    section_gold_dirs: Iterable[Path] | None = None,
    ids: set[str] | None = None,
) -> None:
    """Persist the section benchmark with full provenance, per-type summary,
    full drop report, and coverage stats."""
    notes = [
        "Per-type recall (intro/method/results/discussion/abstract) is DIAGNOSTIC: "
        "a low value can mean text was MISFILED to another type, not lost; "
        "_total_body is the layout-drop alarm.",
        "_total_body is type-agnostic only WITHIN BODY_SECTION_TYPES; text bibr "
        "misclassified to a non-body type (unknown/title/references) is excluded "
        "from the prediction total — confirm a low _total_body recall against the "
        "PDF before attributing it to the layout model.",
        "Sections whose gold header is not printed in the PDF anchor as 'unanchored' "
        "and are excluded from per-type scoring; their body text is absorbed into the "
        "preceding slice and still captured in _total_body.",
    ]
    gold_dir_list = [Path(d) for d in section_gold_dirs] if section_gold_dirs is not None else None
    output = {
        "metric_family": "sections",
        "metrics_version": METRICS_VERSION,
        "section_metrics_version": SECTION_METRICS_VERSION,
        "generated_at": (
            datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        ),
        "bibr_commit": bibr_commit(),
        "bibr_dirty": bibr_dirty(),
        "eval_code_sha256": eval_code_sha256(),
        "predictions_dir": str(predictions_dir) if predictions_dir is not None else None,
        "predictions_tree_sha256": (
            predictions_tree_sha256(predictions_dir, ids) if predictions_dir is not None else None
        ),
        "prediction_provenance": (
            summarize_prediction_provenance(predictions_dir, ids)
            if predictions_dir is not None
            else None
        ),
        "section_gold_dirs": [str(d) for d in gold_dir_list] if gold_dir_list is not None else None,
        "section_gold_tree_sha256": (
            gold_tree_sha256(gold_dir_list, pattern="*.sectiongold.json")
            if gold_dir_list is not None
            else None
        ),
        "per_type": per_type,
        "drop_report": drop_rows,
        "coverage": coverage,
        "notes": notes,
    }
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    logger.info("Section results saved to %s", output_path)


# ---------------------------------------------------------------------------
# Diagnostic field metrics (keywords + author affiliation/email/orcid/corresponding)
# ---------------------------------------------------------------------------


def _set_f1(e_set: set, g_set: set) -> float | None:
    """Set F1; None when gold empty (no signal), 0.0 when gold present but extraction empty."""
    if not g_set:
        return None
    if not e_set:
        return 0.0
    tp = len(e_set & g_set)
    p = tp / len(e_set)
    r = tp / len(g_set)
    return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


def keywords_f1(e_kws, g_kws) -> float | None:
    """Set-F1 over casefolded, whitespace-collapsed keywords. Gold empty/missing -> None."""

    def norm(ks):
        return {" ".join(k.split()).casefold() for k in ks if k and k.strip()}

    return _set_f1(norm(e_kws or []), norm(g_kws or []))


def email_f1(e_authors, g_authors) -> float | None:
    """Set-F1 over lowercased author emails (paper-level). Gold has none -> None."""

    def emails(authors):
        return {a.get("email", "").strip().lower() for a in authors if a.get("email", "").strip()}

    return _set_f1(emails(e_authors or []), emails(g_authors or []))


def email_attributed_f1(e_authors, g_authors) -> float | None:
    """Author-attributed Set-F1 over ``(normalized_family, email)`` pairs.

    Catches email swaps between authors that paper-level ``email_f1`` ignores.
    """

    def pairs(authors):
        return {
            (_normalize_name(a.get("family") or ""), a.get("email", "").strip().lower())
            for a in authors
            if a.get("email", "").strip()
        }

    return _set_f1(pairs(e_authors or []), pairs(g_authors or []))


_ORCID_PREFIXES = (
    "https://www.orcid.org/",
    "http://www.orcid.org/",
    "https://orcid.org/",
    "http://orcid.org/",
    "www.orcid.org/",
    "orcid.org/",
    "orcid:",
)


def _normalize_orcid(orcid: str) -> str:
    cleaned = orcid.strip()
    lower = cleaned.lower()
    for prefix in _ORCID_PREFIXES:
        if lower.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            break
    cleaned = cleaned.rstrip("/")
    if cleaned.endswith("x"):
        cleaned = cleaned[:-1] + "X"
    return cleaned


def orcid_f1(e_authors, g_authors) -> float | None:
    """Set-F1 over normalized author ORCIDs (paper-level). Gold has none -> None."""

    def orcids(authors):
        return {_normalize_orcid(a.get("orcid", "")) for a in authors if a.get("orcid", "").strip()}

    return _set_f1(orcids(e_authors or []), orcids(g_authors or []))


def orcid_attributed_f1(e_authors, g_authors) -> float | None:
    """Author-attributed Set-F1 over ``(normalized_family, normalized_orcid)`` pairs."""

    def pairs(authors):
        return {
            (_normalize_name(a.get("family") or ""), _normalize_orcid(a.get("orcid", "")))
            for a in authors
            if a.get("orcid", "").strip()
        }

    return _set_f1(pairs(e_authors or []), pairs(g_authors or []))


def corresponding_acc(e_authors, g_authors) -> float | None:
    """1.0 iff normalized family names flagged corresponding match gold exactly.

    Gold flags none -> None.
    """

    def flagged(authors):
        return {
            _normalize_name(a.get("family") or "")
            for a in authors
            if a.get("corresponding") and (a.get("family") or "").strip()
        }

    g_set = flagged(g_authors or [])
    if not g_set:
        return None
    return 1.0 if flagged(e_authors or []) == g_set else 0.0


def _given_compatible(e_given: str, g_given: str) -> bool:
    """True when two normalized non-empty given names match or share a first initial."""
    if e_given == g_given:
        return True
    e_toks = _strip_punctuation(e_given).split()
    g_toks = _strip_punctuation(g_given).split()
    if not e_toks or not g_toks:
        return False
    e0, g0 = e_toks[0], g_toks[0]
    if e0 == g0:
        return True
    return (len(e0) == 1 and g0.startswith(e0)) or (len(g0) == 1 and e0.startswith(g0))


def _pair_authors(e_authors: list[dict], g_authors: list[dict]) -> list[tuple[dict, dict | None]]:
    """Pair each gold author to at most one extracted author.

    Prefers a ``(family, given)`` match (with diacritic stripping and initial
    tolerance) before falling back to the first unused same-family author,
    preserving slot consumption even when gold has an empty affiliation.
    """
    used: set[int] = set()
    paired: list[tuple[dict, dict | None]] = []
    for g in g_authors:
        g_family = _normalize_name(g.get("family") or "")
        g_given = _normalize_name(g.get("given") or "")
        match_idx: int | None = None
        if g_given:
            for i, e in enumerate(e_authors):
                if i in used:
                    continue
                if _normalize_name(e.get("family") or "") == g_family:
                    e_given = _normalize_name(e.get("given") or "")
                    if e_given and _given_compatible(e_given, g_given):
                        match_idx = i
                        break
        if match_idx is None:
            for i, e in enumerate(e_authors):
                if i in used:
                    continue
                if _normalize_name(e.get("family") or "") == g_family:
                    match_idx = i
                    break
        if match_idx is not None:
            used.add(match_idx)
            paired.append((g, e_authors[match_idx]))
        else:
            paired.append((g, None))
    return paired


def _normalize_affiliation(text: str) -> str:
    return _strip_punctuation(_normalize_nfkc_text(text))


def affiliation_sim(e_authors, g_authors) -> float | None:
    """Mean symmetric ``token_sort_ratio / 100`` over NFKC/casefolded/diacritic-stripped
    affiliations for paired authors.

    Replaces case-sensitive ``token_set_ratio`` (which scored ``"MIT"`` vs
    ``"mit"`` at 0.0 and single-token subsets like ``"of"`` at 1.0). Averaged
    only over pairs where gold has a non-empty affiliation.
    """
    from rapidfuzz.fuzz import token_sort_ratio

    sims: list[float] = []
    for g, e in _pair_authors(e_authors or [], g_authors or []):
        g_aff = _normalize_affiliation(g.get("affiliation") or "")
        if not g_aff:
            continue
        e_aff = _normalize_affiliation((e.get("affiliation") or "") if e else "")
        sims.append(token_sort_ratio(e_aff, g_aff) / 100.0 if e_aff else 0.0)
    if not sims:
        return None
    return sum(sims) / len(sims)


def affiliation_exact_rate(e_authors, g_authors) -> float | None:
    """Simple fraction of gold-affiliation authors with an exact normalized match."""
    hits: list[float] = []
    for g, e in _pair_authors(e_authors or [], g_authors or []):
        g_aff = _normalize_affiliation(g.get("affiliation") or "")
        if not g_aff:
            continue
        e_aff = _normalize_affiliation((e.get("affiliation") or "") if e else "")
        hits.append(1.0 if e_aff == g_aff else 0.0)
    if not hits:
        return None
    return sum(hits) / len(hits)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


# Reference metric -> (count prefix, denominator the macro value divides by).
# ref_*_acc is correct/matched_pairs; ref_doi_recall is correct/gold-refs-with-a-DOI.
REF_FIELD_METRIC_COUNTS = {
    "ref_title_acc": ("title", "matched_pairs"),
    "ref_year_acc": ("year", "matched_pairs"),
    "ref_author_acc": ("author", "matched_pairs"),
    "ref_journal_acc": ("journal", "matched_pairs"),
    "ref_volume_acc": ("volume", "matched_pairs"),
    "ref_pages_acc": ("pages", "matched_pairs"),
    "ref_doi_recall": ("doi", "gold_refs_with_field"),
}


def ref_field_counts(
    extracted_refs: list[dict],
    ground_truth_refs: list[dict],
    match: ReferenceMatchResult | None = None,
) -> dict[str, int]:
    """Per-paper reference denominators behind the ``ref_*`` accuracies.

    Returns ``gold_refs`` plus, per field, ``<field>_gold`` (gold references
    carrying it) and ``<field>_matched`` (matched pairs whose gold side carries
    it). These are what the macro means hide: an ``ref_pages_acc`` of 0.0 over
    a single matched reference weighs the same as one over fifty. Pooling them
    across the corpus gives the micro-averaged companions, and
    ``<field>_gold / gold_refs`` gives the coverage fraction the metric was
    actually computed over.

    Pass a ``match_references()`` result to reuse a shared matching pass.
    """
    if match is None:
        match = match_references(extracted_refs, ground_truth_refs)
    counts: dict[str, int] = {
        "gold_refs": match.n_gold,
        # Gold references with nothing to match on, set aside by ref_matching_f1.
        "gold_refs_unmatchable": match.n_gold_unmatchable,
    }
    for field, presence in match.gold_has_field.items():
        counts[f"{field}_gold"] = sum(presence)
        counts[f"{field}_matched"] = 0

    for gi, _ei in match.pairs:
        for field, presence in match.gold_has_field.items():
            if presence[gi]:
                counts[f"{field}_matched"] += 1
    return counts


def _printed_title(extracted: str, ground_truth: dict) -> str:
    """The gold title in the language of the extracted one.

    A paper can print its title and its authors' names in two languages. Gold
    then lists the others as ``title_alternatives`` and, for an author, as
    ``name_alternatives``. Each printed version is right, but one that mixes
    them is not: the extraction is scored against the one that fits it best.
    """
    versions: list[str] = [ground_truth.get("title") or ""]
    versions += ground_truth.get("title_alternatives") or []
    return max(versions, key=lambda version: title_soft_match(extracted, version) or 0.0)


def _printed_authors(extracted: list[dict], gold: list[dict]) -> list[dict]:
    """The gold authors, each under the printed name that fits an extracted author best."""

    def fit(author: dict) -> float:
        exact = (authors_exact_f1([e], [author]) or 0.0 for e in extracted)
        similar = (authors_fullname_f1([e], [author]) or 0.0 for e in extracted)
        return max(exact, default=0.0) + max(similar, default=0.0)

    out = []
    for author in gold:
        others = [{**author, **name} for name in author.get("name_alternatives") or []]
        out.append(max([author, *others], key=fit) if others else author)
    return out


def score_paper(extracted: dict, ground_truth: dict) -> dict[str, object]:
    """Compute all metrics for one paper.

    Args:
        extracted: Dict from extract_comparable() or extract_comparable_from_json().
        ground_truth: Dict with matching keys from ground truth DataFrame row.

    Returns:
        Float scores keyed by metric, plus the reference field counts.
        A score is None when the ground truth lacks the field.
    """
    e_title = extracted.get("title") or ""
    g_title = _printed_title(e_title, ground_truth)
    e_doi = extracted.get("doi") or ""
    # Gold loader provides doi_printed (page authority); the plain doi column
    # doubles as join key with a paper_id fallback. Legacy Crossref GT only
    # has doi.
    if "doi_printed" in ground_truth:
        g_doi = ground_truth.get("doi_printed") or ""
    else:
        g_doi = ground_truth.get("doi") or ""
    e_abstract = extracted.get("abstract") or ""
    g_abstract = ground_truth.get("abstract") or ""
    e_authors = extracted.get("authors") or []
    g_authors = _printed_authors(e_authors, ground_truth.get("authors") or [])
    e_refs = extracted.get("references") or []
    g_refs = ground_truth.get("references") or []
    e_ref_count = extracted.get("reference_count") or 0
    g_ref_count = ground_truth.get("reference_count") or 0

    scores: dict[str, object] = {
        "title_soft": title_soft_match(e_title, g_title),
        "title_exact_norm": title_exact_norm(e_title, g_title),
        "doi_match": doi_match(e_doi, g_doi),
        "abstract_rouge_l": abstract_rouge_l(e_abstract, g_abstract),
        "abstract_ned": abstract_ned(e_abstract, g_abstract),
        "authors_f1": authors_family_f1(e_authors, g_authors),
        "authors_fullname_f1": authors_fullname_f1(e_authors, g_authors),
        "authors_exact_f1": authors_exact_f1(e_authors, g_authors),
        "first_author": first_author_match(e_authors, g_authors),
        "ref_count_ratio": references_count_ratio(e_ref_count, g_ref_count),
        "ref_count_exact": references_count_exact(e_ref_count, g_ref_count),
    }
    # One shared reference-matching pass feeds all ref metrics, so the
    # matrix is built once per paper instead of three times.
    ref_match = match_references(e_refs, g_refs)
    scores["ref_matching_f1"] = ref_matching_f1(e_refs, g_refs, match=ref_match)
    # Diagnostic field metrics: None when gold lacks the signal (excluded from aggregates).
    scores["keywords_f1"] = keywords_f1(extracted.get("keywords"), ground_truth.get("keywords"))
    scores["affiliation_sim"] = affiliation_sim(e_authors, g_authors)
    scores["affiliation_exact_rate"] = affiliation_exact_rate(e_authors, g_authors)
    scores["email_f1"] = email_f1(e_authors, g_authors)
    scores["email_attributed_f1"] = email_attributed_f1(e_authors, g_authors)
    scores["orcid_f1"] = orcid_f1(e_authors, g_authors)
    scores["orcid_attributed_f1"] = orcid_attributed_f1(e_authors, g_authors)
    scores["corresponding_acc"] = corresponding_acc(e_authors, g_authors)
    # Field-level reference scores on raw extraction (primary).
    scores.update(ref_field_scores(e_refs, g_refs, match=ref_match))
    # Denominators behind those accuracies — never a metric itself, but what the
    # micro-averaged companions and the gold-coverage annotations pool over.
    scores["ref_field_counts"] = ref_field_counts(e_refs, g_refs, match=ref_match)
    return scores


def evaluate(papers: list, ground_truth_df: pd.DataFrame) -> pd.DataFrame:
    """Match papers to ground truth (filename first, DOI fallback) and score each.

    Args:
        papers: List of bibr.paper.Paper objects.
        ground_truth_df: DataFrame from load_ground_truth_gold().

    Returns:
        DataFrame with one row per matched paper, columns for DOI + all metrics.
    """
    return _evaluate_extracted(
        [extract_comparable(p) for p in papers],
        ground_truth_df,
    )


def evaluate_json_exports(
    json_dir: Path,
    ground_truth_df: pd.DataFrame,
    ids: set[str] | None = None,
    report: dict | None = None,
) -> pd.DataFrame:
    """Load JSON exports from a directory and evaluate against ground truth.

    Args:
        json_dir: Directory containing bibr JSON export files.
        ground_truth_df: DataFrame from load_ground_truth_gold().
        ids: Optional set of file stems to restrict scoring to (e.g. a fixed
            subsample so cells stay comparable on the same papers).
        report: Optional dict filled in with run bookkeeping the DataFrame
            cannot carry — ``prediction_ids`` (stems actually loaded),
            ``unmatched_ids`` (predictions no ground-truth row claimed), and
            ``duplicate_gold_matches`` (predictions blocked from double-scoring
            an already-matched gold paper).

    Returns:
        DataFrame with one row per matched paper, columns for DOI + all metrics.
    """
    extracted_list = []
    prediction_ids = []
    for json_path in _scored_prediction_paths(json_dir, ids):
        try:
            with open(json_path) as f:
                data = json.load(f)
            extracted = extract_comparable_from_json(data)
            if not extracted.get("file_name"):
                extracted["file_name"] = json_path.stem
            extracted_list.append(extracted)
            prediction_ids.append(json_path.stem)
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to load %s: %s", json_path.name, e)

    if report is not None:
        report["prediction_ids"] = prediction_ids

    return _evaluate_extracted(extracted_list, ground_truth_df, report=report)


def _evaluate_extracted(
    extracted_list: list[dict],
    ground_truth_df: pd.DataFrame,
    report: dict | None = None,
) -> pd.DataFrame:
    """Score a list of extracted dicts against ground truth.

    Matches by ``file_name`` (exact lowercase basename, then file stem) FIRST,
    and falls back to normalized DOI only when filename matching fails.
    Enforces strict 1-to-1 gold consumption so a hallucinated DOI can never
    mis-join onto or double-score another paper's gold record.
    """
    gt_rows: list[dict] = []
    gt_by_filename: dict[str, int] = {}
    gt_by_stem: dict[str, int] = {}
    gt_by_doi: dict[str, int] = {}
    for _, row in ground_truth_df.iterrows():
        idx = len(gt_rows)
        row_dict = row.to_dict()
        gt_rows.append(row_dict)
        raw_fname = str(row_dict.get("file_name") or "").strip()
        if raw_fname:
            key = raw_fname.lower()
            gt_by_filename.setdefault(key, idx)
            stem = Path(raw_fname).stem.lower()
            if stem:
                gt_by_stem.setdefault(stem, idx)
        doi_key = normalize_doi(str(row_dict.get("doi") or ""))
        if doi_key:
            gt_by_doi.setdefault(doi_key, idx)

    used_gold: set[int] = set()
    results = []
    unmatched_ids: list[str] = []
    duplicate_gold_matches: list[str] = []
    matched = 0
    for extracted in extracted_list:
        gt_idx: int | None = None
        raw_fname = str(extracted.get("file_name") or "").strip()
        if raw_fname:
            fname_key = raw_fname.lower()
            cand = gt_by_filename.get(fname_key)
            if cand is None:
                stem_key = Path(raw_fname).stem.lower()
                if stem_key:
                    cand = gt_by_stem.get(stem_key)
            if cand is not None:
                gt_idx = cand

        # Fall back to normalized DOI only when filename did not match.
        if gt_idx is None:
            doi_key = normalize_doi(str(extracted.get("doi") or ""))
            if doi_key:
                gt_idx = gt_by_doi.get(doi_key)

        pred_label = Path(raw_fname).stem if raw_fname else (extracted.get("doi") or "")
        if gt_idx is None:
            logger.warning(
                "No ground truth for DOI=%s file=%s",
                extracted.get("doi", ""),
                extracted.get("file_name", ""),
            )
            unmatched_ids.append(pred_label)
            continue

        if gt_idx in used_gold:
            logger.warning(
                "Duplicate match to already-scored gold paper %s from prediction %s; skipping",
                gt_rows[gt_idx].get("file_name") or gt_rows[gt_idx].get("doi"),
                pred_label,
            )
            duplicate_gold_matches.append(pred_label)
            unmatched_ids.append(pred_label)
            continue

        used_gold.add(gt_idx)
        gt = gt_rows[gt_idx]
        matched += 1
        scores = score_paper(extracted, gt)
        scores["doi"] = extracted.get("doi") or gt.get("doi") or ""
        scores["file_name"] = extracted.get("file_name") or gt.get("file_name") or ""
        scores["abstained"] = bool(extracted.get("abstained"))
        results.append(scores)

    logger.info("Matched %d / %d papers to ground truth", matched, len(extracted_list))

    if report is not None:
        report["unmatched_ids"] = sorted(unmatched_ids)
        report["duplicate_gold_matches"] = sorted(duplicate_gold_matches)

    if not results:
        return pd.DataFrame()

    df = _apply_abstentions(pd.DataFrame(results))
    id_cols = [c for c in ["doi", "file_name", "abstained"] if c in df.columns]
    metric_cols = [c for c in df.columns if c not in id_cols]
    return df[id_cols + metric_cols]


def _apply_abstentions(df: pd.DataFrame) -> pd.DataFrame:
    """Null the metrics a front-matter abstention suppressed.

    An abstention is a refusal to assert, not a wrong answer, so scoring it 0.0
    would understate quality *and* let the pipeline be penalised for its own
    safety guard. None is already the established "nothing to score here" value:
    the summary table drops it rather than averaging it as 0, and
    ``paper_passes_floors`` never fails a paper on a None metric. The abstention
    stays visible via the ``abstained`` column and the abstention rate, so
    abstaining more cannot quietly buy a better score.

    The pre-suppression value of every suppressed field is kept in a shadow
    ``<col>__preabstention`` column so ``save_results`` can also report the
    abstention-penalized companion mean. Report both means so a run cannot
    appear better merely by abstaining on difficult inputs.
    """
    if "abstained" not in df.columns:
        return df
    mask = df["abstained"].fillna(False).astype(bool)
    if not mask.any():
        return df
    for col in ABSTENTION_SUPPRESSED_COLS:
        if col in df.columns:
            df[f"{col}{_PREABSTENTION_SUFFIX}"] = df[col]
            df.loc[mask, col] = None
    return df


def append_missing_papers(results: pd.DataFrame, missing_ids: Iterable[str]) -> pd.DataFrame:
    """Add a scored row for every attempted paper that produced no prediction.

    A paper that crashes upstream writes no prediction file, so it is absent
    from the artifact entirely and the means are computed over the survivors.
    Omitting failed papers can inflate the measured quality of the run.

    Each missing paper is therefore scored 0.0 on every ``FLOORS`` metric (a
    paper that produced nothing recovered nothing) and left None everywhere
    else, and flagged ``missing`` so it is greppable and never confused with an
    abstention (a refusal to assert) or with a real 0.0.
    """
    df = results.copy()
    if "missing" in df.columns:
        df["missing"] = df["missing"].fillna(False).astype(bool)
    else:
        df["missing"] = False

    ids = sorted({str(i) for i in missing_ids})
    if not ids:
        return df

    rows = []
    for paper_id in ids:
        row: dict = {"file_name": paper_id, "missing": True}
        if "doi" in df.columns or df.empty:
            row["doi"] = ""
        if "abstained" in df.columns or df.empty:
            row["abstained"] = False
        row.update(dict.fromkeys(FLOORS, 0.0))
        rows.append(row)

    out = pd.DataFrame(rows) if df.empty else pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    out["missing"] = out["missing"].fillna(False).astype(bool)
    if "abstained" in out.columns:
        out["abstained"] = out["abstained"].fillna(False).astype(bool)
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

# Primary metrics: the headline quality signal shown in the summary table and
# gated by --threshold. Each measures bibr's extraction quality against the
# print-verbatim gold on a field the gold can judge fairly.
PRIMARY_METRIC_COLS = [
    "title_soft",
    "doi_match",
    "abstract_rouge_l",
    "authors_fullname_f1",
    "ref_matching_f1",
    "ref_title_acc",
    "ref_year_acc",
    "ref_doi_recall",
]

# Diagnostic metrics: still computed per-paper and emitted in the --output JSON
# (eval_guard + the published GROBID head-to-head table depend on several of
# these), printed under a clearly-labeled diagnostics section, but NEVER part
# of the --threshold gate or the pass_rate floors. They are redundant with a
# primary metric, tail/field-coverage views, or (formerly ref_doi_recall_enriched)
# would contradict the print-verbatim gold principle.
DIAGNOSTIC_METRIC_COLS = [
    "title_exact_norm",
    "abstract_ned",
    "authors_exact_f1",
    "authors_f1",
    "first_author",
    "ref_count_ratio",
    "ref_count_exact",
    "ref_doi_precision",
    "ref_author_acc",
    "ref_author_recall",
    "ref_author_f1",
    "ref_journal_acc",
    "ref_volume_acc",
    "ref_pages_acc",
    "keywords_f1",
    "affiliation_sim",
    "affiliation_exact_rate",
    "email_f1",
    "email_attributed_f1",
    "orcid_f1",
    "orcid_attributed_f1",
    "corresponding_acc",
]

METRIC_COLS = PRIMARY_METRIC_COLS + DIAGNOSTIC_METRIC_COLS


def _print_metric_row(results: pd.DataFrame, col: str) -> None:
    # None/NaN = gold lacks the field for that paper — excluded, not averaged as 0.
    series = results[col].dropna()
    if series.empty:
        print(f"{col:<25} {'—':>8} {'—':>8} {'—':>8} {'—':>8} {'—':>8} {0:>5}")
        return
    print(
        f"{col:<25} {series.mean():>8.3f} {series.quantile(0.10):>8.3f} {series.median():>8.3f}"
        f" {series.min():>8.3f} {series.max():>8.3f} {len(series):>5}"
    )


def _paper_rows(results: pd.DataFrame) -> list[dict]:
    """DataFrame → per-paper dicts with NaN normalised to None.

    Shadow ``__preabstention`` columns are internal plumbing and stay out of
    the artifact.
    """
    cols = [c for c in results.columns if not c.endswith(_PREABSTENTION_SUFFIX)]
    frame = results[cols]
    return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")


def _split_abstained(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Partition per-paper rows into (scored, abstained)."""
    abstained = [r for r in rows if r.get("abstained")]
    scored = [r for r in rows if not r.get("abstained")]
    return scored, abstained


def _papers_passed_count(rows: list[dict], floors: dict[str, float] = FLOORS) -> int:
    return sum(1 for row in rows if not row.get("abstained") and paper_passes_floors(row, floors))


def _pass_rate_full_cohort(rows: list[dict], floors: dict[str, float] = FLOORS) -> float | None:
    """Pass rate over every attempted paper, with an abstention scored as a fail."""
    if not rows:
        return None
    return _papers_passed_count(rows, floors) / len(rows)


def print_summary(results: pd.DataFrame) -> None:
    """Print aggregate metrics summary.

    Alongside the usual mean/median, prints ``p10`` (10th percentile) per
    metric and a paper-level ``pass_rate`` (fraction of papers whose primary
    metrics all clear ``validation_metrics.FLOORS``) — the mean is saturated
    near 1.0 and can't surface a handful of papers
    that regressed badly; p10/pass_rate are tail-sensitive.
    """
    if results.empty:
        print("No results to summarize.")
        return

    print(f"\nEvaluation Summary ({len(results)} papers)")
    print("=" * 75)
    print(f"{'Metric':<25} {'Mean':>8} {'p10':>8} {'Median':>8} {'Min':>8} {'Max':>8} {'N':>5}")
    print("-" * 75)

    for col in PRIMARY_METRIC_COLS:
        if col in results.columns:
            _print_metric_row(results, col)

    paper_rows = _paper_rows(results)
    scored, abstained = _split_abstained(paper_rows)
    pr = _pass_rate_full_cohort(paper_rows, FLOORS)
    print("-" * 75)
    print(
        f"paper-level pass_rate (floors: {', '.join(f'{k}>={v}' for k, v in FLOORS.items())})"
        f" = {'—' if pr is None else f'{pr:.3f}'}"
        f"  (n={len(paper_rows)}, abstentions count as failures)"
    )
    missing = [r for r in paper_rows if r.get("missing")]
    if missing:
        print(
            f"missing (attempted, no prediction — scored 0.0 on every floor): "
            f"{len(missing)} / {len(paper_rows)}"
        )
    if abstained:
        real = [r for r in paper_rows if not r.get("missing")] or paper_rows
        excl = pass_rate(scored, FLOORS)
        print(
            f"abstained (front-matter, scored as failures): {len(abstained)}"
            f" / {len(real)} = {len(abstained) / len(real):.3f}"
        )
        # Printed only so a pre-v4 artifact can be recognised, never as the
        # headline: this is the survivors-only number, and it rises every time
        # the pipeline abstains on a paper it would have failed.
        print(
            f"pass_rate_excl_abstained (pre-v4 definition, NOT comparable) ="
            f" {'—' if excl is None else f'{excl:.3f}'}  (n={len(scored)})"
        )
        print(
            "per-metric means above still exclude abstained papers; the penalized"
            " companion is <metric>.mean_incl_abstained in the --output JSON"
        )

    diagnostic_present = [c for c in DIAGNOSTIC_METRIC_COLS if c in results.columns]
    if diagnostic_present:
        print("-" * 75)
        print("Diagnostic (not extraction quality — excluded from pass_rate; see code)")
        for col in diagnostic_present:
            _print_metric_row(results, col)

    print("=" * 75)


def _abstention_penalized_mean(results: pd.DataFrame, col: str) -> float | None:
    """Mean of ``col`` with abstained papers restored to their raw value.

    None when nothing was suppressed (the companion would just repeat ``mean``).
    """
    shadow = f"{col}{_PREABSTENTION_SUFFIX}"
    if shadow not in results.columns:
        return None
    series = results[col].where(results[col].notna(), results[shadow]).dropna()
    return round(float(series.mean()), 4) if len(series) else None


def _ref_coverage_annotations(results: pd.DataFrame, col: str) -> dict:
    """Micro-averaged companion + gold coverage for a reference metric.

    Both answer questions the macro mean cannot. ``gold_field_coverage`` is the
    fraction of transcribed gold references that actually carry the field: gold
    prints reference DOIs only when the page does (~18%) and its page-range
    coverage is a known transcription gap (~44%), so neither metric may be read
    as full coverage. ``micro_*`` pools the per-paper numerators/denominators
    instead of averaging ratios, so a paper with three matched references stops
    weighing as much as one with fifty.

    The numerator is reconstructed as ``round(macro_value * denominator)`` from
    the value ``ref_field_scores`` already returned, so each paper adds to the
    micro exactly the correct count its macro value implies. A paper whose gold
    carries the field but whose matched pairs do not (extraction lost the
    bibliography, or no reference matched) scores 0.0 in the macro; its
    ``<field>_gold`` references enter the micro denominator as misses, so the
    micro does not skip the papers the macro scores worst. Papers whose gold
    lacks the field are null in the macro and add nothing to either.
    """
    if "ref_field_counts" not in results.columns or col not in results.columns:
        return {}
    field, denom_kind = REF_FIELD_METRIC_COUNTS[col]
    denom_key = f"{field}_gold" if denom_kind == "gold_refs_with_field" else f"{field}_matched"

    correct = denominator = gold_with_field = gold_refs = 0
    for value, counts in zip(results[col], results["ref_field_counts"], strict=False):
        if not isinstance(counts, dict):
            continue
        gold_refs += int(counts.get("gold_refs", 0))
        gold_with_field += int(counts.get(f"{field}_gold", 0))
        if value is None or pd.isna(value):
            continue
        n = int(counts.get(denom_key, 0))
        if n:
            correct += round(float(value) * n)
            denominator += n
        else:
            # Gold carries the field, no matched pair does: the macro's 0.0.
            denominator += int(counts.get(f"{field}_gold", 0))

    return {
        "micro_mean": round(correct / denominator, 4) if denominator else None,
        "micro_correct": correct,
        "micro_denominator": denominator,
        "micro_denominator_kind": denom_kind,
        "gold_field_coverage": round(gold_with_field / gold_refs, 4) if gold_refs else None,
    }


def _simple_summary(
    results: pd.DataFrame,
    per_paper: list[dict],
    prediction_provenance: dict[str, Any] | None,
) -> dict[str, Any]:
    """Human-explanatory headline counts and exact-match rates alongside advanced metrics."""

    def _exact_rate(col: str, target: float = 1.0) -> dict[str, Any] | None:
        if col not in results.columns:
            return None
        series = results[col].dropna()
        if series.empty:
            return None
        k = int((series >= target).sum())
        n = int(len(series))
        return {"k": k, "n": n, "rate": round(k / n, 4)}

    passed_k = _papers_passed_count(per_paper, FLOORS)
    attempted_n = len(per_paper)
    return {
        "papers_passed": {
            "k": passed_k,
            "n": attempted_n,
            "rate": round(passed_k / attempted_n, 4) if attempted_n else None,
        },
        "exact_title": _exact_rate("title_exact_norm"),
        "exact_doi": _exact_rate("doi_match"),
        "exact_author_list": _exact_rate("authors_exact_f1"),
        "exact_ref_count": _exact_rate("ref_count_exact"),
        "val_warning_rate": (
            prediction_provenance.get("val_warning_rate")
            if isinstance(prediction_provenance, dict)
            else None
        ),
    }


def check_quality_gate(
    results: pd.DataFrame,
    *,
    threshold: float | None = None,
    min_pass_rate: float | None = None,
    max_missing_rate: float | None = None,
    max_abstention_rate: float | None = None,
    unmatched_ids: Iterable[str] | None = None,
    max_unmatched: int | None = None,
) -> list[str]:
    """Evaluate release/CI quality gates on ``results``; returns list of failure messages.

    Fixes two subtle holes in naive threshold checks:
    - ``NaN`` or empty primary metrics FAIL loudly instead of passing vacuously.
    - When front-matter abstentions occurred, ``threshold`` checks the
      abstention-penalized mean (``mean_incl_abstained``) so abstaining on
      difficult papers can never buy a gate pass.
    """
    failed: list[str] = []
    if results.empty:
        if any(
            v is not None for v in (threshold, min_pass_rate, max_missing_rate, max_abstention_rate)
        ):
            failed.append("no scored papers (empty results)")
        return failed

    if threshold is not None:
        for col in PRIMARY_METRIC_COLS:
            if col not in results.columns:
                failed.append(f"{col}: missing column (< {threshold:.3f})")
                continue
            penalized = (
                _abstention_penalized_mean(results, col)
                if col in ABSTENTION_SUPPRESSED_COLS
                else None
            )
            if penalized is not None:
                mean_val = penalized
                label = f"{col} (incl. abstained)"
            else:
                series = results[col].dropna()
                if series.empty:
                    failed.append(f"{col}: no scorable papers (NaN) < {threshold:.3f}")
                    continue
                mean_val = float(series.mean())
                label = col
            if math.isnan(mean_val):
                failed.append(f"{label}: NaN < {threshold:.3f}")
            elif mean_val < threshold:
                failed.append(f"{label}: {mean_val:.3f} < {threshold:.3f}")

    per_paper = _paper_rows(results)
    if min_pass_rate is not None:
        pr = _pass_rate_full_cohort(per_paper, FLOORS)
        if pr is None or pr < min_pass_rate:
            shown = "None" if pr is None else f"{pr:.3f}"
            failed.append(f"pass_rate: {shown} < {min_pass_rate:.3f}")

    if max_missing_rate is not None:
        missing = [r for r in per_paper if r.get("missing")]
        miss_rate = len(missing) / len(per_paper) if per_paper else 1.0
        if miss_rate > max_missing_rate:
            failed.append(
                f"missing_rate: {miss_rate:.3f} ({len(missing)}/{len(per_paper)}) "
                f"> {max_missing_rate:.3f}"
            )

    if max_abstention_rate is not None:
        evaluated = [r for r in per_paper if not r.get("missing")]
        abstained = [r for r in evaluated if r.get("abstained")]
        abs_rate = len(abstained) / len(evaluated) if evaluated else 0.0
        if abs_rate > max_abstention_rate:
            failed.append(
                f"abstention_rate: {abs_rate:.3f} ({len(abstained)}/{len(evaluated)}) "
                f"> {max_abstention_rate:.3f}"
            )

    if max_unmatched is not None:
        unmatched = list(unmatched_ids or [])
        if len(unmatched) > max_unmatched:
            failed.append(f"papers_unmatched: {len(unmatched)} > {max_unmatched}")

    return failed


def save_results(
    results: pd.DataFrame,
    output_path: Path,
    *,
    predictions_dir: Path | None = None,
    gold_dirs: Iterable[Path] | None = None,
    ids: set[str] | None = None,
    expected_ids: Iterable[str] | None = None,
    unmatched_ids: Iterable[str] | None = None,
    duplicate_gold_matches: Iterable[str] | None = None,
) -> None:
    """Save evaluation results to JSON for CI regression tracking.

    The artifact is self-describing: it records which bibr checkout scored it,
    which prediction and gold files it scored (by content digest), aggregated
    prediction provenance, both simple explanatory headline rates and detailed
    distribution metrics, and which version of the metric definitions produced
    the numbers.
    """
    if results.empty:
        return

    summary = {}
    for col in METRIC_COLS:
        if col in results.columns:
            series = results[col].dropna()
            vals = [float(v) for v in series.tolist()]
            ci = cluster_bootstrap_ci(vals) if vals else None
            block: dict[str, Any] = {
                "mean": round(float(series.mean()), 4) if len(series) else None,
                "ci_95": [round(ci[0], 4), round(ci[1], 4)] if ci is not None else None,
                "p10": round(float(series.quantile(0.10)), 4) if len(series) else None,
                "median": round(float(series.median()), 4) if len(series) else None,
                "min": round(float(series.min()), 4) if len(series) else None,
                "max": round(float(series.max()), 4) if len(series) else None,
                "n": int(len(series)),
            }
            if col in ABSTENTION_SUPPRESSED_COLS:
                penalized = _abstention_penalized_mean(results, col)
                if penalized is not None:
                    block["mean_incl_abstained"] = penalized
            if col in REF_FIELD_METRIC_COUNTS:
                block.update(_ref_coverage_annotations(results, col))
            summary[col] = block

    # NaN → None so the JSON carries null (json.dump would emit bare NaN).
    per_paper = _paper_rows(results)
    scored, abstained = _split_abstained(per_paper)
    missing = [r for r in per_paper if r.get("missing")]
    # Denominator for the abstention rate stays the papers that actually ran, so
    # adding --expected-ids cannot dilute (and loosen) the abstention gate.
    evaluated = [r for r in per_paper if not r.get("missing")]
    unmatched = sorted(unmatched_ids or [])
    duplicates = sorted(duplicate_gold_matches or [])
    gold_dir_list = [Path(d) for d in gold_dirs] if gold_dirs is not None else None
    pred_prov = (
        summarize_prediction_provenance(predictions_dir, ids)
        if predictions_dir is not None
        else None
    )
    passed_k = _papers_passed_count(per_paper, FLOORS)
    pass_binary = [
        1.0 if (not r.get("abstained") and paper_passes_floors(r, FLOORS)) else 0.0
        for r in per_paper
    ]
    pass_ci = cluster_bootstrap_ci(pass_binary, binary=True) if pass_binary else None

    output = {
        # --- provenance: what produced this artifact ---
        "metric_family": "metadata",
        "metrics_version": METRICS_VERSION,
        "generated_at": (
            datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        ),
        "bibr_commit": bibr_commit(),
        "bibr_dirty": bibr_dirty(),
        "eval_code_sha256": eval_code_sha256(),
        "predictions_dir": str(predictions_dir) if predictions_dir is not None else None,
        "predictions_tree_sha256": (
            predictions_tree_sha256(predictions_dir, ids) if predictions_dir is not None else None
        ),
        "prediction_provenance": pred_prov,
        "gold_dirs": [str(d) for d in gold_dir_list] if gold_dir_list is not None else None,
        "gold_tree_sha256": (
            gold_tree_sha256(gold_dir_list) if gold_dir_list is not None else None
        ),
        "expected_ids_sha256": expected_ids_sha256(expected_ids),
        # --- denominators: what was attempted vs what survived ---
        "papers_attempted": len(per_paper),
        "papers_evaluated": len(evaluated),
        "papers_missing": len(missing),
        "missing_rate": round(len(missing) / len(per_paper), 4) if per_paper else None,
        "missing_ids": sorted(r.get("file_name") or r.get("doi") or "" for r in missing),
        "papers_unmatched": len(unmatched),
        "unmatched_ids": unmatched,
        "duplicate_gold_matches": duplicates,
        # --- simple explanatory summary + detailed metric blocks ---
        "simple_summary": _simple_summary(results, per_paper, pred_prov),
        "metrics": summary,
        "pass_rate": _pass_rate_full_cohort(per_paper, FLOORS),
        "pass_rate_ci_95": [round(pass_ci[0], 4), round(pass_ci[1], 4)] if pass_ci else None,
        "papers_passed_k": passed_k,
        "papers_failed_k": len(per_paper) - passed_k,
        "pass_rate_n": len(per_paper),
        "pass_rate_excl_abstained": pass_rate(scored, FLOORS),
        "pass_rate_excl_abstained_n": len(scored),
        "papers_scored": len(scored),
        "abstained": len(abstained),
        "n_abstained": len(abstained),
        "abstention_rate": round(len(abstained) / len(evaluated), 4) if evaluated else None,
        "abstained_ids": sorted(r.get("file_name") or r.get("doi") or "" for r in abstained),
        "per_paper": per_paper,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Results saved to %s", output_path)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Evaluate bibr extraction accuracy")
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory of pre-computed JSON exports to evaluate",
    )
    parser.add_argument(
        "--gold-dirs",
        "--gold-dir",
        type=Path,
        nargs="+",
        help=(
            "Directories of independently prepared bibr gold exports, one JSON file per paper. "
            "Required for metadata scoring."
        ),
    )
    parser.add_argument(
        "--ids-file",
        type=Path,
        help=(
            "Optional file of result stems (one per line, '#' comments ok) to "
            "restrict scoring to a fixed subsample so cells stay comparable."
        ),
    )
    parser.add_argument(
        "--expected-ids",
        help=(
            "Papers the run was supposed to cover: either a JSON file of ids "
            "(list, or an object with a 'members' list) or a named set_id from an "
            "explicit --evaluation-sets registry. Every expected id with no prediction is "
            "scored 0.0 on each pass_rate floor metric instead of vanishing from "
            "the denominator."
        ),
    )
    parser.add_argument(
        "--evaluation-sets",
        type=Path,
        help="Optional JSON registry containing a 'sets' list for named --expected-ids.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Path to save evaluation results JSON (for CI regression tracking)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Fail if any primary metric mean (incl. abstained) is NaN or below this value",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        help="Fail if full-cohort paper-level pass_rate drops below this value",
    )
    parser.add_argument(
        "--max-missing-rate",
        type=float,
        help="Fail if missing-paper fraction exceeds this value",
    )
    parser.add_argument(
        "--max-abstention-rate",
        type=float,
        help="Fail if front-matter abstention rate exceeds this value",
    )
    parser.add_argument(
        "--max-unmatched",
        type=int,
        help="Fail if unmatched predictions exceed this integer count",
    )
    parser.add_argument(
        "--sections",
        action="store_true",
        help="Run the section-text recall benchmark (vs *.sectiongold.json artifacts).",
    )
    parser.add_argument(
        "--section-gold-dirs",
        type=Path,
        nargs="+",
        help="Directories containing *.sectiongold.json artifacts; required with --sections.",
    )
    parser.add_argument(
        "--drop-report-top",
        type=int,
        default=40,
        help="How many worst (paper, section) rows to print from the drop report.",
    )
    args = parser.parse_args()
    if args.sections and not args.section_gold_dirs:
        parser.error("--sections requires --section-gold-dirs with your gold artifacts")
    if not args.sections and not args.gold_dirs:
        parser.error("metadata scoring requires --gold-dirs with your gold exports")

    ids = None
    if args.ids_file:
        ids = {
            ln.strip()
            for ln in args.ids_file.read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        }
        print(f"Restricting scoring to {len(ids)} subsample ids from {args.ids_file}")

    if args.sections:
        section_gold_dirs = args.section_gold_dirs
        print(
            f"\nSection benchmark: predictions={args.results_dir}, "
            f"artifacts={[str(d) for d in section_gold_dirs]}"
        )
        per_type, drop_rows, coverage = evaluate_sections(
            args.results_dir, section_gold_dirs, ids=ids
        )
        if not per_type:
            print("No section scores produced (no artifact↔prediction matches).")
            raise SystemExit(1)
        print_section_summary(per_type, coverage)
        print(f"\nWorst {min(args.drop_report_top, len(drop_rows))} sections (drop report):")
        print(
            f"{'paper_id':<22}{'type':<14}{'ref_tok':>8}{'uni_rec':>9}{'shingle':>9}{'pages':>14}"
        )
        for r in drop_rows[: args.drop_report_top]:
            sh = f"{r['shingle_recall']:.3f}" if r["shingle_recall"] is not None else "—"
            print(
                f"{r['paper_id']:<22}{r['section_type']:<14}{r['ref_tokens']:>8}"
                f"{r['unigram_recall']:>9.3f}{sh:>9}{str(r['pages']):>14}"
            )
        if args.output:
            save_section_results(
                per_type,
                drop_rows,
                coverage,
                args.output,
                predictions_dir=args.results_dir,
                section_gold_dirs=section_gold_dirs,
                ids=ids,
            )
            print(f"\nSection results saved to {args.output}")
        raise SystemExit(0)

    print(f"Loading gold ground truth from {len(args.gold_dirs)} dir(s)...")
    gt_df = load_ground_truth_gold(args.gold_dirs)
    print(f"Ground truth: {len(gt_df)} papers")

    print(f"\nEvaluating JSON exports from: {args.results_dir}")
    run_report: dict = {}
    results = evaluate_json_exports(args.results_dir, gt_df, ids=ids, report=run_report)
    had_matched = not results.empty

    expected: set[str] | None = None
    if args.expected_ids:
        expected = load_expected_ids(args.expected_ids, registry_path=args.evaluation_sets)
        if ids is not None:
            expected &= ids
        absent = sorted(expected - set(run_report.get("prediction_ids") or []))
        print(
            f"Expected {len(expected)} paper(s) from {args.expected_ids}; "
            f"{len(absent)} produced no prediction"
        )
        if absent:
            print("  scored 0.0 on every pass_rate floor metric: " + ", ".join(absent))
        results = append_missing_papers(results, absent)

    if results.empty:
        print("No papers matched ground truth!")
        raise SystemExit(1)

    unmatched = run_report.get("unmatched_ids") or []
    if unmatched:
        print(
            f"\n{len(unmatched)} prediction(s) matched no ground-truth row: {', '.join(unmatched)}"
        )

    print_summary(results)

    if args.output:
        save_results(
            results,
            args.output,
            predictions_dir=args.results_dir,
            gold_dirs=args.gold_dirs,
            ids=ids,
            expected_ids=expected,
            unmatched_ids=unmatched,
            duplicate_gold_matches=run_report.get("duplicate_gold_matches"),
        )
        print(f"\nResults saved to {args.output}")

    if not had_matched:
        print("\nNo papers matched ground truth (all expected papers were missing).")
        raise SystemExit(1)

    # CI quality gate — primary metrics + explicit cohort/pass-rate gates.
    gate_active = any(
        v is not None
        for v in (
            args.threshold,
            args.min_pass_rate,
            args.max_missing_rate,
            args.max_abstention_rate,
            args.max_unmatched,
        )
    )
    if gate_active:
        failed = check_quality_gate(
            results,
            threshold=args.threshold,
            min_pass_rate=args.min_pass_rate,
            max_missing_rate=args.max_missing_rate,
            max_abstention_rate=args.max_abstention_rate,
            unmatched_ids=unmatched,
            max_unmatched=args.max_unmatched,
        )
        if failed:
            print("\nQuality gate FAILED:")
            for f in failed:
                print(f"  - {f}")
            raise SystemExit(1)
        else:
            print("\nQuality gate PASSED")

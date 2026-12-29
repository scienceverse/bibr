"""Machine-enforced feature maturity registry and public exposure gating for bibr.

Any setting or capability that is unimplemented, internal-only, or lacks
benchmark evidence on current builds is classified explicitly here:

- ``INTERNAL``: hidden from generated public docs and default
  ``bibr config example --full`` output. Still accepted at runtime for internal
  experiments and development work.
- ``EXPERIMENTAL``: opt-in or not yet validated on current builds; visibly
  labeled ``[Experimental]`` in public docs and templates.
- ``BETA``: validated on development / partial cohorts, still in Alpha/Beta
  until full locked holdout verification completes.
- ``VALIDATED``: measured against locked gold/holdout benchmarks on the current
  build with documented simple and advanced metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class FeatureMaturity(StrEnum):
    INTERNAL = "internal"
    EXPERIMENTAL = "experimental"
    BETA = "beta"
    VALIDATED = "validated"

    @property
    def is_public(self) -> bool:
        return self is not FeatureMaturity.INTERNAL


# Explicit per-setting maturity overrides. Settings not listed here default to
# FeatureMaturity.BETA (standard alpha/beta configuration surface).
# Every key here is checked against live GlobalSettings in
# tests/test_feature_maturity_gate.py so renamed or deleted settings cannot drift.
SETTING_MATURITY: dict[str, FeatureMaturity] = {
    # Reserved / unimplemented figure vision extraction tier
    "FIG_EXTRACT": FeatureMaturity.INTERNAL,
    "FIG_PROVIDER": FeatureMaturity.INTERNAL,
    "FIG_MODEL": FeatureMaturity.INTERNAL,
    "FIG_BASE_URL": FeatureMaturity.INTERNAL,
    "FIG_RATE_LIMIT_RPM": FeatureMaturity.INTERNAL,
    "FIG_MAX_TOKENS": FeatureMaturity.INTERNAL,
    "FIG_TIMEOUT_SECONDS": FeatureMaturity.INTERNAL,
    "FIG_MAX_FIGURES": FeatureMaturity.INTERNAL,
    "FIG_MAX_CONCURRENCY": FeatureMaturity.INTERNAL,
    "FIG_MIN_CROP_PX": FeatureMaturity.INTERNAL,
    # Offline batch LLM layer (internal)
    "LLM_BATCH_MODEL": FeatureMaturity.INTERNAL,
    "LLM_BATCH_POLL_INTERVAL_S": FeatureMaturity.INTERNAL,
    # Internal research / rollout / dark pipeline flags
    "PIPELINE_DOCUMENT_LAYER": FeatureMaturity.INTERNAL,
    "PIPELINE_TITLE_PREFER_BYLINE_ADJACENT": FeatureMaturity.INTERNAL,
    "PIPELINE_INTEGRITY_STATEMENT_MODE": FeatureMaturity.INTERNAL,
    "PIPELINE_SCAN_ARTICLE_SPLIT": FeatureMaturity.INTERNAL,
    "PIPELINE_OUTLINE_HEADINGS": FeatureMaturity.INTERNAL,
    # Internal layout resolver experiments
    "LAYOUT_OVERLAP_RESOLVER": FeatureMaturity.INTERNAL,
    "LAYOUT_READ_ORDER_FALLBACK": FeatureMaturity.INTERNAL,
    # Internal local rulebook ablation switches
    "FRONT_TAGGER_RULES": FeatureMaturity.INTERNAL,
    "EQUATION_REPAIR_GLITCHES": FeatureMaturity.INTERNAL,
    "CITATION_RULE_TIER3": FeatureMaturity.INTERNAL,
    "FUNDING_RULES": FeatureMaturity.INTERNAL,
    "AFFILIATION_RULES": FeatureMaturity.INTERNAL,
    "CONTRIBUTION_RULES": FeatureMaturity.INTERNAL,
    # Training-data capture & multi-recognizer consensus/escalation (internal)
    "REF_TRAINING_DATA_DIR": FeatureMaturity.INTERNAL,
    "OCR_CONSENSUS_BACKEND": FeatureMaturity.INTERNAL,
    "OCR_CONSENSUS_URL": FeatureMaturity.INTERNAL,
    "OCR_CONSENSUS_MODEL": FeatureMaturity.INTERNAL,
    "OCR_CONSENSUS_PROFILE": FeatureMaturity.INTERNAL,
    "OCR_CONSENSUS_THRESHOLD": FeatureMaturity.INTERNAL,
    "OCR_CONSENSUS_ESCALATE_SHARE": FeatureMaturity.INTERNAL,
    "OCR_CONSENSUS_PAGE_KINDS": FeatureMaturity.INTERNAL,
    "OCR_ESCALATION_BACKEND": FeatureMaturity.INTERNAL,
    "OCR_ESCALATION_URL": FeatureMaturity.INTERNAL,
    "OCR_ESCALATION_MODEL": FeatureMaturity.INTERNAL,
    "OCR_ESCALATION_PROFILE": FeatureMaturity.INTERNAL,
    # Opt-in experimental features (visible with explicit [Experimental] tag)
    "LLM_MERGED_CORE_METADATA": FeatureMaturity.EXPERIMENTAL,
    "LLM_POINTER_OUTPUTS": FeatureMaturity.EXPERIMENTAL,
    "ML_FRONT_TAGGER_MODE": FeatureMaturity.EXPERIMENTAL,
    "OCR_NATIVE_TEXT_FORMULA_NUMBER": FeatureMaturity.EXPERIMENTAL,
    "MCP_ENABLED": FeatureMaturity.EXPERIMENTAL,
    "FIGURE_IMAGES": FeatureMaturity.EXPERIMENTAL,
}


def setting_maturity(env_name: str) -> FeatureMaturity:
    """Return the declared maturity tier for a setting's canonical env var name."""
    return SETTING_MATURITY.get(env_name.upper(), FeatureMaturity.BETA)


@dataclass(frozen=True)
class CapabilitySpec:
    """Declarative maturity + validation mapping for a user-facing bibr capability.

    ``validation_module_id`` is the canonical ``bibr.*`` module ID owned by bibr
    and consumed by ``bibr-validation/store/validation.toml`` and ScienceVerse
    Platform. Extraction modes/arms (such as ``standard`` vs ``xl``) live in
    ``supported_systems`` (mapped to ``system`` in validation evidence), never
    baked into the module ID.
    """

    id: str
    title: str
    maturity: FeatureMaturity
    validation_module_id: str | None
    simple_metrics: tuple[str, ...]
    advanced_metrics: tuple[str, ...]
    supported_systems: tuple[str, ...] = ()
    notes: str = ""

    @property
    def public_surface(self) -> bool:
        return self.maturity.is_public

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "title": self.title,
            "maturity": self.maturity.value,
            "public_surface": self.public_surface,
            "validation_module_id": self.validation_module_id,
            "supported_systems": list(self.supported_systems),
            "simple_metrics": list(self.simple_metrics),
            "advanced_metrics": list(self.advanced_metrics),
            "notes": self.notes,
        }


# Honest Alpha capability registry. Capabilities stay EXPERIMENTAL or BETA until
# backed by current-build locked validation evidence exported into ScienceVerse Platform.
# Canonical bibr.* validation module IDs are owned here; downstream registries
# (bibr-validation and platform) assert parity against PUBLIC_VALIDATION_MODULE_IDS.
CAPABILITY_REGISTRY: tuple[CapabilitySpec, ...] = (
    CapabilitySpec(
        id="whole_paper",
        title="Whole-paper extraction (born-digital PDFs)",
        maturity=FeatureMaturity.BETA,
        validation_module_id="bibr.paper",
        supported_systems=("standard", "xl"),
        simple_metrics=("pass_rate", "title_exact_norm", "doi_match", "authors_exact_f1"),
        advanced_metrics=(
            "title_soft",
            "authors_fullname_f1",
            "abstract_rouge_l",
            "ref_matching_f1",
        ),
        notes="Paper-level verdict across born-digital papers; standard (no-LLM) and xl (LLM) arms are tracked via `system`.",
    ),
    CapabilitySpec(
        id="front_matter",
        title="Front-matter metadata (title, DOI, authors, abstract)",
        maturity=FeatureMaturity.BETA,
        validation_module_id="bibr.front",
        supported_systems=("standard", "xl"),
        simple_metrics=("title_exact_norm", "doi_match", "authors_exact_f1"),
        advanced_metrics=("title_soft", "authors_fullname_f1", "abstract_rouge_l", "abstract_ned"),
        notes="Standard (no-LLM) and XL (LLM) extraction arms are tracked separately via `system`; awaiting metrics_version=8 re-score.",
    ),
    CapabilitySpec(
        id="references_extraction",
        title="Bibliography segmentation & parsing",
        maturity=FeatureMaturity.BETA,
        validation_module_id="bibr.references",
        simple_metrics=(
            "ref_count_exact",
            "ref_year_acc",
            "ref_doi_precision",
            "ref_author_recall",
        ),
        advanced_metrics=("ref_matching_f1", "ref_title_acc", "ref_doi_recall", "ref_author_f1"),
        notes="Geometry segmenter + NER parser evaluated on gold cohorts.",
    ),
    CapabilitySpec(
        id="section_text_and_classification",
        title="Section text recovery & IMRaD classification",
        maturity=FeatureMaturity.BETA,
        validation_module_id="bibr.sections",
        simple_metrics=("presence_rate", "layout_recall"),
        advanced_metrics=("unigram_recall", "micro_unigram_recall", "shingle_recall"),
        notes="Evaluated via --sections against section-gold artifacts.",
    ),
    CapabilitySpec(
        id="table_extraction",
        title="Table structure & cell extraction",
        maturity=FeatureMaturity.EXPERIMENTAL,
        validation_module_id="bibr.tables",
        simple_metrics=(
            "tables_found_f1",
            "exact_shape_acc",
            "numeric_cell_f1",
            "latex_residue_rate",
        ),
        advanced_metrics=("teds", "teds_struct", "grits_top", "grits_con"),
        notes="Scorer ready (evaluation.table_metrics); awaiting PubTabNet/PubTables-1M & internal table gold runs.",
    ),
    CapabilitySpec(
        id="equation_extraction",
        title="Equations & reported statistical triples",
        maturity=FeatureMaturity.EXPERIMENTAL,
        validation_module_id="bibr.equations",
        simple_metrics=("eq_count_exact", "stat_triple_exact_f1"),
        advanced_metrics=("formula_norm_match", "formula_ned"),
        notes="Scorer ready (evaluation.aspect_metrics); pending locked equation gold run.",
    ),
    CapabilitySpec(
        id="integrity_statements",
        title="Research-integrity statements (COI, funding, ethics, data)",
        maturity=FeatureMaturity.EXPERIMENTAL,
        validation_module_id="bibr.statements",
        simple_metrics=(
            "presence_precision",
            "presence_recall",
            "presence_f1",
            "exact_presence_acc",
        ),
        advanced_metrics=("token_f1", "overrun_rate"),
        notes="Scorer ready (evaluation.aspect_metrics); pending statement-gold merge & scoring.",
    ),
    CapabilitySpec(
        id="citation_linking",
        title="In-text citation & figure/table cross-references",
        maturity=FeatureMaturity.EXPERIMENTAL,
        validation_module_id="bibr.xref",
        simple_metrics=("xref_bib_f1", "xref_target_acc", "xref_figure_f1", "xref_table_f1"),
        advanced_metrics=("xref_span_f1", "xref_unlinked_rate"),
        notes="Scorer ready (evaluation.aspect_metrics); pending JATS relation gold scoring.",
    ),
    CapabilitySpec(
        id="url_extraction",
        title="Printed URL & repository link extraction",
        maturity=FeatureMaturity.EXPERIMENTAL,
        validation_module_id="bibr.urls",
        simple_metrics=("url_exact_f1", "url_truncated_rate"),
        advanced_metrics=("url_norm_f1", "url_table_f1"),
        notes="Scorer ready (evaluation.aspect_metrics); pending gold evaluation.",
    ),
    CapabilitySpec(
        id="affiliation_and_ror",
        title="Author affiliations, emails, ORCIDs & ROR matching",
        maturity=FeatureMaturity.EXPERIMENTAL,
        validation_module_id="bibr.affiliations",
        simple_metrics=(
            "affiliation_exact_rate",
            "email_attributed_f1",
            "orcid_attributed_f1",
            "ror_exact_f1",
        ),
        advanced_metrics=(
            "affiliation_sim",
            "affiliation_token_f1",
            "author_affil_pair_f1",
            "fragmentation_ratio",
        ),
        notes="Scorer upgraded in metrics_version=8; pending locked cohort evaluation.",
    ),
    CapabilitySpec(
        id="scanned_pdf_ocr",
        title="Scanned PDF OCR (PaddleOCR-VL / GLM-OCR / Cloud Vision)",
        maturity=FeatureMaturity.EXPERIMENTAL,
        validation_module_id="bibr.scans",
        simple_metrics=("pass_rate", "title_exact_norm", "ref_count_exact"),
        advanced_metrics=("abstract_ned", "ref_matching_f1", "layout_recall"),
        notes="Requires dedicated scanned-PDF cohort evaluation.",
    ),
    CapabilitySpec(
        id="non_pdf_inputs",
        title="Native DOCX, JATS XML, HTML, and ePub ingest",
        maturity=FeatureMaturity.EXPERIMENTAL,
        validation_module_id="bibr.inputs",
        simple_metrics=("pass_rate", "title_exact_norm", "exact_shape_acc"),
        advanced_metrics=("ref_matching_f1", "teds", "unigram_recall"),
        notes="Contract-tested; awaiting dedicated multi-format gold accuracy runs.",
    ),
    CapabilitySpec(
        id="figure_analysis",
        title="Vision-LLM figure content analysis",
        maturity=FeatureMaturity.INTERNAL,
        validation_module_id=None,
        simple_metrics=(),
        advanced_metrics=(),
        notes="Not yet implemented; hidden from public docs and default config templates.",
    ),
)


def public_capabilities() -> list[CapabilitySpec]:
    """Capabilities permitted on the public documentation/CLI surface."""
    return [cap for cap in CAPABILITY_REGISTRY if cap.public_surface]


PUBLIC_VALIDATION_MODULE_IDS: tuple[str, ...] = tuple(
    cap.validation_module_id
    for cap in CAPABILITY_REGISTRY
    if cap.public_surface and cap.validation_module_id is not None
)
CANONICAL_BIBR_MODULE_IDS: tuple[str, ...] = PUBLIC_VALIDATION_MODULE_IDS


def validation_module_ids() -> tuple[str, ...]:
    """Canonical ``bibr.*`` validation module IDs owned by this package."""
    return PUBLIC_VALIDATION_MODULE_IDS

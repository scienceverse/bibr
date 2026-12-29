"""Deterministic frozen replayed Crossref/Resolver paired A/B evaluation for Strategy-1 DOI verification.

Because offline ``declan`` runs pass ``--no-crossref``, DOI enrichment must be
verified on a deterministic frozen provider-response benchmark that replays
identical Crossref and Resolver payloads through:
- BEFORE: the committed pre-Phase-2.4 (``61634cea``) Strategy-1 DOI lookup +
  DOI-identity-only ``consolidate(mode="replace")`` logic.
- AFTER: the new shared Strategy-1 DOI verification, on-demand Resolver/Crossref
  fallback, Trap 1-4 protections, ``consolidate(mode="replace")``, and ``check_bibs``.

Covers 38 realistic frozen reference cases across all 7 required categories:
1. Clean matching DOIs (9 cases) -> 0 false vetoes
2. Self-DOI empty-title probes (4 cases) -> 0 lost self-DOI matches
3. +2 yr online-first DOIs (4 cases) -> recovered via fallback in Crossref & Resolver
4. Wrong/typo DOIs pointing to different papers (8 cases) -> 100% vetoed, 0 overwrites
5. Edition / erratum / related-work collisions (5 cases) -> 100% vetoed
6. Explicit DOI-404s (3 cases) -> no Crossref title-search fallthrough / no raw hijack
7. Generic titles & insufficient-evidence unverified DOIs (5 cases) -> bad collisions
   vetoed, clean generic accepted, bare/minimal DOIs marked unverified (not score=100)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Literal
from unittest import mock

import httpx

from bibr.clients.crossref import CrossrefClient
from bibr.config import GlobalSettings, ResolverOptions
from bibr.enrich.check import check_bibs
from bibr.enrich.consolidate import CONSOLIDATABLE_FIELDS, _doi_key, consolidate_bibs
from bibr.enrich.references import (
    _build_match,
    _build_match_from_candidate,
    enrich_paper_identity,
    enrich_references,
    enrichment_export_status,
)
from bibr.enrich.schemas import CrossrefWorkItem
from bibr.models import PaperMetadata
from bibr.paper import ExternalMatch, PaperReference

Category = Literal[
    "clean_doi",
    "self_doi_probe",
    "online_first_plus_2yr",
    "wrong_paper_doi",
    "edition_erratum_collision",
    "doi_404",
    "generic_and_unverified",
]


@dataclass(frozen=True)
class ReplayedCase:
    case_id: str
    category: Category
    provider: Literal[
        "crossref", "resolver", "resolver_authoritative", "resolver_fallback", "consolidate_only"
    ]
    expect_match: bool
    expect_overwrite_blocked: bool = False
    expect_score_100: bool = False
    expect_conflicting_diagnostic: bool = False
    expect_lookup_outcome: str | None = None
    expect_check_status: str | None = None
    is_self_doi: bool = False
    # Input reference / paper metadata
    ref_kwargs: dict[str, Any] = field(default_factory=dict)
    raw_string: str | None = None
    # Frozen provider payloads
    crossref_works: dict[str, Any] | int | None = (
        None  # dict message or HTTP status code (e.g. 404)
    )
    crossref_search: list[dict[str, Any]] = field(default_factory=list)
    resolver_doi: dict[str, Any] | None = None
    resolver_search: list[dict[str, Any]] = field(default_factory=list)
    resolver_fallback_search: list[dict[str, Any]] = field(default_factory=list)
    resolver_raw_search: list[dict[str, Any]] = field(default_factory=list)
    # Direct bib_match payload for consolidate_only defense-in-depth cases
    injected_match: dict[str, Any] | None = None
    registration_agency: str | None = None


def _cr_work(
    doi: str,
    title: str | None,
    authors: list[dict[str, Any]] | None,
    year: int | None,
    *,
    container: str | None = "Journal of Experimental Science",
    volume: str | None = "42",
    page: str | None = "100-115",
    work_type: str = "journal-article",
    publisher: str = "Academic Press",
) -> dict[str, Any]:
    msg: dict[str, Any] = {"DOI": doi, "type": work_type, "publisher": publisher}
    if title is not None:
        msg["title"] = [title]
    if authors is not None:
        msg["author"] = authors
    if year is not None:
        msg["issued"] = {"date-parts": [[year]]}
    if container is not None:
        msg["container-title"] = [container]
    if volume is not None:
        msg["volume"] = volume
    if page is not None:
        msg["page"] = page
    return msg


def _res_cand(
    doi: str | None,
    title: str | None,
    authors: list[dict[str, Any]] | None,
    year: int | None,
    *,
    container: str | None = "Journal of Experimental Science",
    volume: str | None = "42",
    first_page: str | None = "100",
    work_type: str = "journal-article",
    source: str = "openalex",
    edition: str | None = None,
) -> dict[str, Any]:
    cand: dict[str, Any] = {
        "source": source,
        "type": work_type,
        "doi": doi,
        "title": title,
        "year": year,
        "authors": authors or [],
        "container": container,
        "volume": volume,
        "first_page": first_page,
    }
    if edition is not None:
        cand["edition"] = edition
    return cand


def build_frozen_cases() -> list[ReplayedCase]:
    """Build >= 30 deterministic frozen Crossref/Resolver reference cases."""
    return [
        # =====================================================================
        # 1. Clean matching DOIs (9 cases — 0 false vetoes!)
        # =====================================================================
        ReplayedCase(
            case_id="clean_01_crossref_exact",
            category="clean_doi",
            provider="crossref",
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 1,
                "doi": "10.1038/s41586-020-2649-2",
                "title": "Array programming with NumPy",
                "authors": "Harris, C. R., Millman, K. J., van der Walt, S. J.",
                "year": 2020,
                "container": "Nature",
                "volume": "585",
                "first_page": "357",
            },
            crossref_works=_cr_work(
                "10.1038/s41586-020-2649-2",
                "Array programming with NumPy",
                [{"given": "Charles R.", "family": "Harris"}],
                2020,
                container="Nature",
                volume="585",
                page="357-362",
            ),
        ),
        ReplayedCase(
            case_id="clean_02_resolver_url_prefix_case",
            category="clean_doi",
            provider="resolver",
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 2,
                "doi": "https://doi.org/10.1037/DEV0000123",
                "title": "Longitudinal trajectories of executive functioning in adolescence",
                "authors": "Miller, A. B., & Chen, L.",
                "year": 2019,
                "container": "Developmental Psychology",
                "volume": "55",
                "first_page": "412",
            },
            resolver_doi=_res_cand(
                "10.1037/dev0000123",
                "Longitudinal trajectories of executive functioning in adolescence",
                [{"given": "Alice B.", "family": "Miller"}],
                2019,
                container="Developmental Psychology",
                volume="55",
                first_page="412",
            ),
        ),
        ReplayedCase(
            case_id="clean_03_year_plus_1_lag",
            category="clean_doi",
            provider="crossref",
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 3,
                "doi": "10.1177/0956797620912345",
                "title": "Replication rates across experimental social psychology",
                "authors": "Keller, S., & Brandt, M.",
                "year": 2021,
                "container": "Psychological Science",
                "volume": "32",
                "first_page": "88",
            },
            crossref_works=_cr_work(
                "10.1177/0956797620912345",
                "Replication rates across experimental social psychology",
                [{"given": "Sarah", "family": "Keller"}],
                2020,
                container="Psychological Science",
                volume="32",
                page="88-102",
            ),
        ),
        ReplayedCase(
            case_id="clean_04_subtitle_omitted",
            category="clean_doi",
            provider="crossref",
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 4,
                "doi": "10.1177/0013916506295573",
                "title": "Mindless eating: The 200 daily food decisions we overlook",
                "authors": "Wansink, B., & Sobal, J.",
                "year": 2007,
                "container": "Environment and Behavior",
                "volume": "39",
                "first_page": "106",
            },
            crossref_works=_cr_work(
                "10.1177/0013916506295573",
                "Mindless eating",
                [{"given": "Brian", "family": "Wansink"}],
                2007,
                container="Environment and Behavior",
                volume="39",
                page="106-123",
            ),
        ),
        ReplayedCase(
            case_id="clean_05_diacritics_umlaut_html_markup",
            category="clean_doi",
            provider="crossref",
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 5,
                "doi": "10.1016/j.soilbio.2018.01.005",
                "title": "Effects of elevated CO2 and O3 on N2O emissions from Müller soil plots",
                "authors": "Müller, K., & González, M.",
                "year": 2018,
                "container": "Soil Biology and Biochemistry",
                "volume": "120",
                "first_page": "14",
            },
            crossref_works=_cr_work(
                "10.1016/j.soilbio.2018.01.005",
                "Effects of elevated CO<sub>2</sub> and O<sub>3</sub> on N<sub>2</sub>O emissions from Mueller soil plots",
                [{"given": "Klaus", "family": "Mueller"}, {"given": "Maria", "family": "Gonzalez"}],
                2018,
                container="Soil Biology and Biochemistry",
                volume="120",
                page="14-24",
            ),
        ),
        ReplayedCase(
            case_id="clean_06_retracted_original_paper",
            category="clean_doi",
            provider="crossref",
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 6,
                "doi": "10.1000/retracted-orig",
                "title": "Attention mechanisms in emergency clinical triage systems",
                "authors": "Patel, R., & Lin, W.",
                "year": 2019,
                "container": "Clinical AI",
                "volume": "4",
                "first_page": "22",
            },
            crossref_works=_cr_work(
                "10.1000/retracted-orig",
                "RETRACTED: Attention mechanisms in emergency clinical triage systems",
                [{"given": "Raj", "family": "Patel"}],
                2019,
                container="Clinical AI",
                volume="4",
                page="22-35",
            ),
        ),
        ReplayedCase(
            case_id="clean_07_organization_author_distinctive_title",
            category="clean_doi",
            provider="resolver",
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 7,
                "doi": "10.1000/who-2020",
                "title": "Global surveillance report on antimicrobial resistance trends",
                "authors": "WHO",
                "year": 2020,
                "container": "WHO Reports",
                "volume": None,
                "first_page": None,
            },
            resolver_doi=_res_cand(
                "10.1000/who-2020",
                "Global surveillance report on antimicrobial resistance trends",
                [{"given": "", "family": "", "literal": "World Health Organization"}],
                2020,
                container="WHO Reports",
                volume=None,
                first_page=None,
            ),
        ),
        ReplayedCase(
            case_id="clean_08_titleless_fingerprint_verified_doi",
            category="clean_doi",
            provider="crossref",
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 8,
                "doi": "10.1038/323533a0",
                "title": "",
                "authors": "D. E. Rumelhart, G. E. Hinton, R. J. Williams",
                "year": 1986,
                "container": "Nature",
                "volume": "323",
                "first_page": "533",
            },
            crossref_works=_cr_work(
                "10.1038/323533a0",
                "Learning representations by back-propagating errors",
                [{"given": "David E.", "family": "Rumelhart"}],
                1986,
                container="Nature",
                volume="323",
                page="533-536",
            ),
        ),
        ReplayedCase(
            case_id="clean_09_swapped_given_family_ocr_surname",
            category="clean_doi",
            provider="crossref",
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 9,
                "doi": "10.1000/swapped-name",
                "title": "Cognitive behavioral interventions in outpatient nutrition care",
                "authors": "Carrard, I., & Kruseman, M.",
                "year": 2017,
                "container": "Appetite",
                "volume": "114",
                "first_page": "71",
            },
            crossref_works=_cr_work(
                "10.1000/swapped-name",
                "Cognitive behavioral interventions in outpatient nutrition care",
                [{"given": "Carrard", "family": "Isabelle"}],
                2017,
                container="Appetite",
                volume="114",
                page="71-79",
            ),
        ),
        # =====================================================================
        # 2. Self-DOI empty-title probes (4 cases — 0 lost self-DOI matches!)
        # =====================================================================
        ReplayedCase(
            case_id="self_01_crossref_probe",
            category="self_doi_probe",
            provider="crossref",
            is_self_doi=True,
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            ref_kwargs={"doi": "10.1234/self-cr", "title": "Self Paper", "published": "2020-05"},
            crossref_works=_cr_work(
                "10.1234/self-cr",
                "Self Paper Full Deposited Title",
                [{"given": "Jane", "family": "Smith"}],
                2020,
            ),
        ),
        ReplayedCase(
            case_id="self_02_resolver_probe",
            category="self_doi_probe",
            provider="resolver",
            is_self_doi=True,
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            ref_kwargs={"doi": "10.1234/self-res", "title": "Resolver Self", "published": "2021"},
            resolver_doi=_res_cand(
                "10.1234/self-res",
                "Resolver Self Paper",
                [{"given": "A.", "family": "Author"}],
                2021,
            ),
        ),
        ReplayedCase(
            case_id="self_03_missing_published_year",
            category="self_doi_probe",
            provider="crossref",
            is_self_doi=True,
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            ref_kwargs={"doi": "10.1234/self-noyear", "title": "No Year Self", "published": None},
            crossref_works=_cr_work(
                "10.1234/self-noyear",
                "Self Paper Without Printed Year",
                [{"given": "B.", "family": "Researcher"}],
                2023,
            ),
        ),
        ReplayedCase(
            case_id="self_04_url_prefixed_uppercase_self_doi",
            category="self_doi_probe",
            provider="resolver_authoritative",
            is_self_doi=True,
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            ref_kwargs={
                "doi": "https://doi.org/10.1038/S41586-021-03819-2",
                "title": "AlphaFold",
                "published": "2021",
            },
            resolver_doi=_res_cand(
                "10.1038/s41586-021-03819-2",
                "Highly accurate protein structure prediction with AlphaFold",
                [{"given": "John", "family": "Jumper"}],
                2021,
                source="crossref",
            ),
        ),
        # =====================================================================
        # 3. +2 yr online-first DOIs (4 cases — RECOVERED via fallback!)
        # =====================================================================
        ReplayedCase(
            case_id="online_first_01_crossref_plus2yr",
            category="online_first_plus_2yr",
            provider="crossref",
            expect_match=True,
            expect_lookup_outcome="search_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 14,
                "doi": "10.1000/of-cr-2020",
                "title": "Deep behavioral dynamics in longitudinal household cohorts",
                "authors": "Smith, J., & Doe, A.",
                "year": 2022,
                "container": "Psychological Science",
                "volume": "33",
                "first_page": "101",
            },
            crossref_works=_cr_work(
                "10.1000/of-cr-2020",
                "Deep behavioral dynamics in longitudinal household cohorts",
                [{"given": "Jane", "family": "Smith"}, {"given": "Anna", "family": "Doe"}],
                2020,
                container="Psychological Science",
                volume="33",
                page="101-118",
            ),
            crossref_search=[
                _cr_work(
                    "10.1000/of-cr-2020",
                    "Deep behavioral dynamics in longitudinal household cohorts",
                    [{"given": "Jane", "family": "Smith"}, {"given": "Anna", "family": "Doe"}],
                    2020,
                    container="Psychological Science",
                    volume="33",
                    page="101-118",
                )
            ],
        ),
        ReplayedCase(
            case_id="online_first_02_resolver_ondemand_prefetch_bypass",
            category="online_first_plus_2yr",
            provider="resolver",
            expect_match=True,
            expect_lookup_outcome="search_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 15,
                "doi": "10.1000/of-res-2021",
                "title": "Neural plasticity across early language acquisition stages",
                "authors": "Garcia, M., & Rossi, L.",
                "year": 2023,
                "container": "Brain and Language",
                "volume": "240",
                "first_page": "55",
            },
            resolver_doi=_res_cand(
                "10.1000/of-res-2021",
                "Neural plasticity across early language acquisition stages",
                [{"given": "Maria", "family": "Garcia"}],
                2021,
                container="Brain and Language",
                volume="240",
                first_page="55",
            ),
            resolver_search=[
                _res_cand(
                    "10.1000/of-res-2021",
                    "Neural plasticity across early language acquisition stages",
                    [{"given": "Maria", "family": "Garcia"}],
                    2021,
                    container="Brain and Language",
                    volume="240",
                    first_page="55",
                )
            ],
        ),
        ReplayedCase(
            case_id="online_first_03_resolver_authoritative_ondemand",
            category="online_first_plus_2yr",
            provider="resolver_authoritative",
            expect_match=True,
            expect_lookup_outcome="search_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 16,
                "doi": "10.1000/of-auth-2019",
                "title": "Adaptive clinical trial designs for rare pediatric diseases",
                "authors": "Nguyen, T. H., & Kim, S.",
                "year": 2021,
                "container": "Biostatistics",
                "volume": "22",
                "first_page": "310",
            },
            resolver_doi=_res_cand(
                "10.1000/of-auth-2019",
                "Adaptive clinical trial designs for rare pediatric diseases",
                [{"given": "Thanh H.", "family": "Nguyen"}],
                2019,
                container="Biostatistics",
                volume="22",
                first_page="310",
                source="crossref",
            ),
            resolver_search=[
                _res_cand(
                    "10.1000/of-auth-2019",
                    "Adaptive clinical trial designs for rare pediatric diseases",
                    [{"given": "Thanh H.", "family": "Nguyen"}],
                    2019,
                    container="Biostatistics",
                    volume="22",
                    first_page="310",
                    source="crossref",
                )
            ],
        ),
        ReplayedCase(
            case_id="online_first_04_resolver_fallback_sources",
            category="online_first_plus_2yr",
            provider="resolver_fallback",
            expect_match=True,
            expect_lookup_outcome="search_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 17,
                "doi": "10.1000/of-fb-2018",
                "title": "Causal inference with interference in clustered social networks",
                "authors": "Hudgens, M. G., & Halloran, M. E.",
                "year": 2020,
                "container": "Journal of Statistical Planning",
                "volume": "204",
                "first_page": "12",
            },
            resolver_doi=_res_cand(
                "10.1000/of-fb-2018",
                "Causal inference with interference in clustered social networks",
                [{"given": "Michael G.", "family": "Hudgens"}],
                2018,
                container="Journal of Statistical Planning",
                volume="204",
                first_page="12",
                source="crossref",
            ),
            resolver_search=[],
            resolver_fallback_search=[
                _res_cand(
                    "10.1000/of-fb-2018",
                    "Causal inference with interference in clustered social networks",
                    [{"given": "Michael G.", "family": "Hudgens"}],
                    2018,
                    container="Journal of Statistical Planning",
                    volume="204",
                    first_page="12",
                    source="openalex",
                )
            ],
        ),
        # =====================================================================
        # 4. Wrong / typo DOIs pointing to completely different papers (8 cases)
        #    100% VETOED, 0 overwrites in consolidate(mode="replace")!
        # =====================================================================
        ReplayedCase(
            case_id="wrong_01_crossref_typo_same_year_journal",
            category="wrong_paper_doi",
            provider="crossref",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 18,
                "doi": "10.1038/s41586-020-9999-1",
                "title": "Neural correlates of spatial working memory in primates",
                "authors": "Smith, J., & Doe, A.",
                "year": 2020,
                "container": "Nature",
                "volume": "580",
                "first_page": "100",
            },
            crossref_works=_cr_work(
                "10.1038/s41586-020-9999-1",
                "Oceanic carbon uptake in Southern Hemisphere gyres",
                [{"given": "Robert", "family": "Jones"}],
                2020,
                container="Nature",
                volume="580",
                page="410-416",
            ),
        ),
        ReplayedCase(
            case_id="wrong_02_resolver_typo_same_year",
            category="wrong_paper_doi",
            provider="resolver_authoritative",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 19,
                "doi": "10.1016/j.cell.2021.05.012",
                "title": "Single-cell chromatin accessibility in human cortical development",
                "authors": "Wang, Y., & Liu, X.",
                "year": 2021,
                "container": "Cell",
                "volume": "184",
                "first_page": "2100",
            },
            resolver_doi=_res_cand(
                "10.1016/j.cell.2021.05.012",
                "Metabolic reprogramming of tumor-infiltrating neutrophils",
                [{"given": "Elena", "family": "Rossi"}],
                2021,
                container="Cell",
                volume="184",
                first_page="3050",
                source="crossref",
            ),
        ),
        ReplayedCase(
            case_id="wrong_03_same_author_adjacent_paper_copypaste",
            category="wrong_paper_doi",
            provider="crossref",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 20,
                "doi": "10.1000/smith-other-2020",
                "title": "Auditory pitch discrimination in bilingual infants",
                "authors": "Smith, J.",
                "year": 2020,
                "container": "Cognition",
                "volume": "195",
                "first_page": "104",
            },
            crossref_works=_cr_work(
                "10.1000/smith-other-2020",
                "Visual crowding effects during rapid serial reading",
                [{"given": "Jane", "family": "Smith"}],
                2020,
                container="Cognition",
                volume="198",
                page="210-225",
            ),
        ),
        ReplayedCase(
            case_id="wrong_04_resolver_no_reentry_via_fallback_or_raw",
            category="wrong_paper_doi",
            provider="resolver_fallback",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 21,
                "doi": "10.1000/poison-doi",
                "title": "Quantum error correction on superconducting surface codes",
                "authors": "Chen, H., & Park, D.",
                "year": 2021,
                "container": "Physical Review X",
                "volume": "11",
                "first_page": "021011",
            },
            raw_string=(
                "21. Chen H, Park D. Quantum error correction on superconducting surface codes. "
                "Physical Review X. 2021;11:021011. https://doi.org/10.1000/poison-doi"
            ),
            resolver_doi=_res_cand(
                "10.1000/poison-doi",
                "Soil microbiome resilience under Mediterranean drought stress",
                [{"given": "Carlos", "family": "Mendez"}],
                2021,
                container="Ecology Letters",
                volume="24",
                first_page="88",
                source="crossref",
            ),
            # Fallback and raw search try to re-introduce the exact rejected DOI
            # OR a different-DOI paper (must respect _doi_agrees and rejected_dois!).
            resolver_fallback_search=[
                _res_cand(
                    "10.1000/poison-doi",
                    "Quantum error correction on superconducting surface codes",
                    [{"given": "Hao", "family": "Chen"}],
                    2021,
                    container="Physical Review X",
                    volume="11",
                    first_page="021011",
                    source="openalex",
                )
            ],
            resolver_raw_search=[
                _res_cand(
                    "10.1000/poison-doi",
                    "Quantum error correction on superconducting surface codes",
                    [{"given": "Hao", "family": "Chen"}],
                    2021,
                    container="Physical Review X",
                    volume="11",
                    first_page="021011",
                    source="crossref",
                )
            ],
        ),
        ReplayedCase(
            case_id="wrong_05_crossref_keeps_conflicting_search_as_diagnostic",
            category="wrong_paper_doi",
            provider="crossref",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_conflicting_diagnostic=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 22,
                "doi": "10.1000/wrong-printed",
                "title": "Deep learning models for automated chest radiograph triage",
                "authors": "Kumar, S., & Lee, J.",
                "year": 2020,
                "container": "Radiology",
                "volume": "295",
                "first_page": "412",
            },
            crossref_works=_cr_work(
                "10.1000/wrong-printed",
                "Paleoclimatic reconstructions from Antarctic ice cores",
                [{"given": "Niels", "family": "Andersen"}],
                2020,
                container="Nature Geoscience",
                volume="13",
                page="77-85",
            ),
            crossref_search=[
                _cr_work(
                    "10.1000/true-paper-other-doi",
                    "Deep learning models for automated chest radiograph triage",
                    [{"given": "Suresh", "family": "Kumar"}, {"given": "Jae", "family": "Lee"}],
                    2020,
                    container="Radiology",
                    volume="295",
                    page="412-422",
                )
            ],
        ),
        ReplayedCase(
            case_id="wrong_06_resolver_keeps_conflicting_search_as_diagnostic",
            category="wrong_paper_doi",
            provider="resolver_authoritative",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_conflicting_diagnostic=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 23,
                "doi": "10.1000/wrong-res-printed",
                "title": "Bayesian hierarchical modeling of vaccine efficacy trials",
                "authors": "Olsen, P., & Brown, K.",
                "year": 2021,
                "container": "Statistics in Medicine",
                "volume": "40",
                "first_page": "1200",
            },
            resolver_doi=_res_cand(
                "10.1000/wrong-res-printed",
                "Medieval agricultural trade routes in northern Italy",
                [{"given": "Marco", "family": "Bellini"}],
                2021,
                container="Economic History Review",
                volume="74",
                first_page="15",
                source="crossref",
            ),
            resolver_search=[
                _res_cand(
                    "10.1000/true-res-other-doi",
                    "Bayesian hierarchical modeling of vaccine efficacy trials",
                    [{"given": "Peter", "family": "Olsen"}],
                    2021,
                    container="Statistics in Medicine",
                    volume="40",
                    first_page="1200",
                    source="crossref",
                )
            ],
        ),
        ReplayedCase(
            case_id="wrong_07_same_surname_initial_conflict",
            category="wrong_paper_doi",
            provider="crossref",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 24,
                "doi": "10.1000/weber-wrong-initial",
                "title": "Risk perception and decision making under climate change",
                "authors": "E. U. Weber",
                "year": 2006,
                "container": "Climatic Change",
                "volume": "77",
                "first_page": "103",
            },
            crossref_works=_cr_work(
                "10.1000/weber-wrong-initial",
                "Risk perception and decision making under climate change",
                [{"given": "Max", "family": "Weber"}],
                2006,
                container="Sociological Essays Archive",
                volume="77",
                page="103-120",
            ),
        ),
        ReplayedCase(
            case_id="wrong_08_consolidate_defense_in_depth_legacy_export",
            category="wrong_paper_doi",
            provider="consolidate_only",
            expect_match=False,
            expect_overwrite_blocked=True,
            ref_kwargs={
                "bib_id": 25,
                "doi": "10.1000/legacy-wrong",
                "title": "Behavioral economics of retirement savings participation",
                "authors": "Madrian, B. C., & Shea, D. F.",
                "year": 2001,
                "container": "Quarterly Journal of Economics",
                "volume": "116",
                "first_page": "1149",
            },
            injected_match={
                "bib_id": 25,
                "service": "crossref",
                "score": 1.0,
                "doi": "10.1000/legacy-wrong",
                "title": "Catalytic hydrogenation of aromatic nitriles over palladium",
                "author": [{"given": "Hans", "family": "Fischer"}],
                "year": 2001,
                "container": "Journal of Catalysis",
                "volume": "201",
                "first_page": "44",
            },
        ),
        # =====================================================================
        # 5. Edition / erratum / related-work collisions (5 cases — 100% vetoed!)
        # =====================================================================
        ReplayedCase(
            case_id="collision_01_erratum_same_year_author",
            category="edition_erratum_collision",
            provider="crossref",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 26,
                "doi": "10.1000/erratum-doi",
                "title": "Defaults and donation decisions in the transplant setting",
                "authors": "Johnson, E. J., & Goldstein, D.",
                "year": 2020,
                "container": "Science",
                "volume": "302",
                "first_page": "1338",
            },
            crossref_works=_cr_work(
                "10.1000/erratum-doi",
                "Erratum: Defaults and donation decisions in the transplant setting",
                [{"given": "Eric J.", "family": "Johnson"}],
                2020,
                container="Science",
                volume="303",
                page="50-50",
            ),
        ),
        ReplayedCase(
            case_id="collision_02_peer_review_work_type",
            category="edition_erratum_collision",
            provider="resolver",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 27,
                "doi": "10.1000/peer-review-doi",
                "title": "Metabolic networks in marine cyanobacteria",
                "authors": "Adams, T., & Clark, R.",
                "year": 2022,
                "container": "eLife",
                "volume": "11",
                "first_page": "e74123",
            },
            resolver_doi=_res_cand(
                "10.1000/peer-review-doi",
                "Review of: Metabolic networks in marine cyanobacteria",
                [{"given": "T.", "family": "Adams"}],
                2022,
                container="eLife",
                volume="11",
                first_page="e74123",
                work_type="peer-review",
            ),
        ),
        ReplayedCase(
            case_id="collision_03_reply_to_commentary",
            category="edition_erratum_collision",
            provider="crossref",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 28,
                "doi": "10.1000/reply-doi",
                "title": "Power posing and neuroendocrine hormone changes",
                "authors": "Carney, D. R., & Cuddy, A. J.",
                "year": 2015,
                "container": "Psychological Science",
                "volume": "26",
                "first_page": "657",
            },
            crossref_works=_cr_work(
                "10.1000/reply-doi",
                "Reply to: Power posing and neuroendocrine hormone changes",
                [{"given": "Dana R.", "family": "Carney"}],
                2015,
                container="Psychological Science",
                volume="26",
                page="660-663",
            ),
        ),
        ReplayedCase(
            case_id="collision_04_explicit_edition_conflict",
            category="edition_erratum_collision",
            provider="resolver",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 29,
                "doi": "10.1000/stats-ed5",
                "title": "Applied Multivariate Statistical Analysis",
                "authors": "Johnson, R. A., & Wichern, D. W.",
                "year": None,
                "edition": "2nd ed.",
                "container": None,
                "volume": None,
                "first_page": None,
            },
            resolver_doi=_res_cand(
                "10.1000/stats-ed5",
                "Applied Multivariate Statistical Analysis (5th Edition)",
                [{"given": "Richard A.", "family": "Johnson"}],
                2002,
                container=None,
                volume=None,
                first_page=None,
                work_type="book",
            ),
        ),
        ReplayedCase(
            case_id="collision_05_classic_book_reprint_year_gap",
            category="edition_erratum_collision",
            provider="crossref",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 30,
                "doi": "10.4324/9780203771587",
                "title": "Statistical power analysis for the behavioral sciences",
                "authors": "Cohen, J.",
                "year": 1988,
                "bib_type": "book",
                "container": None,
                "volume": None,
                "first_page": None,
            },
            crossref_works=_cr_work(
                "10.4324/9780203771587",
                "Statistical Power Analysis for the Behavioral Sciences",
                [{"given": "Jacob", "family": "Cohen"}],
                2013,
                container=None,
                volume=None,
                page=None,
                work_type="book",
            ),
            crossref_search=[
                _cr_work(
                    "10.4324/9780203771587",
                    "Statistical Power Analysis for the Behavioral Sciences",
                    [{"given": "Jacob", "family": "Cohen"}],
                    2013,
                    container=None,
                    volume=None,
                    page=None,
                    work_type="book",
                )
            ],
        ),
        # =====================================================================
        # 6. Explicit DOI-404s (3 cases — retain explicit no-fallthrough!)
        # =====================================================================
        ReplayedCase(
            case_id="doi404_01_skips_crossref_search",
            category="doi_404",
            provider="crossref",
            expect_match=False,
            expect_lookup_outcome="doi_404",
            expect_check_status="unchecked",
            ref_kwargs={
                "bib_id": 31,
                "doi": "10.1000/does-not-exist",
                "title": "A Long Searchable Title That Must Not Trigger Crossref Search On 404",
                "authors": "Taylor, P.",
                "year": 2021,
                "container": "Nature",
                "volume": "590",
                "first_page": "12",
            },
            crossref_works=404,
            crossref_search=[
                _cr_work(
                    "10.1000/does-not-exist",
                    "A Long Searchable Title That Must Not Trigger Crossref Search On 404",
                    [{"given": "Paul", "family": "Taylor"}],
                    2021,
                )
            ],
        ),
        ReplayedCase(
            case_id="doi404_02_unregistered_agency_none_check",
            category="doi_404",
            provider="crossref",
            expect_match=False,
            expect_lookup_outcome="doi_404",
            expect_check_status="doi_unregistered",
            registration_agency="none",
            ref_kwargs={
                "bib_id": 32,
                "doi": "10.1000/unregistered-999",
                "title": "Unregistered Citation With Typo DOI",
                "authors": "Roe, R.",
                "year": 2019,
                "container": "Journal of Things",
                "volume": "7",
                "first_page": "10",
            },
            crossref_works=404,
        ),
        ReplayedCase(
            case_id="doi404_03_no_raw_string_hijack",
            category="doi_404",
            provider="resolver_fallback",
            expect_match=False,
            expect_lookup_outcome="doi_404",
            expect_check_status="unchecked",
            ref_kwargs={
                "bib_id": 33,
                "doi": "10.1000/crossref-404-raw",
                "title": "A Reference Whose Printed DOI Returns Explicit 404",
                "authors": "Kopf, M.",
                "year": 1994,
                "container": "Nature",
                "volume": "368",
                "first_page": "339",
            },
            raw_string=(
                "33. Kopf M. A Reference Whose Printed DOI Returns Explicit 404. "
                "Nature. 1994;368:339-342. https://doi.org/10.1000/crossref-404-raw"
            ),
            resolver_doi=None,
            crossref_works=404,
            resolver_raw_search=[
                _res_cand(
                    "10.1000/other-doi",
                    "A Reference Whose Printed DOI Returns Explicit 404",
                    [{"given": "M.", "family": "Kopf"}],
                    1994,
                    container="Nature",
                    volume="368",
                    first_page="339",
                )
            ],
        ),
        # =====================================================================
        # 7. Generic titles & insufficient-evidence unverified DOIs (5 cases)
        # =====================================================================
        ReplayedCase(
            case_id="generic_01_wrong_journal_volume_vetoed",
            category="generic_and_unverified",
            provider="crossref",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 34,
                "doi": "10.1000/intro-wrong-journal",
                "title": "Introduction",
                "authors": "Smith, J.",
                "year": 2020,
                "container": "Handbook of Emotion Regulation",
                "volume": "3",
                "first_page": "1",
            },
            crossref_works=_cr_work(
                "10.1000/intro-wrong-journal",
                "Introduction",
                [{"given": "John", "family": "Smith"}],
                2020,
                container="Journal of Unrelated Studies",
                volume="48",
                page="1-5",
            ),
        ),
        ReplayedCase(
            case_id="generic_02_wrong_author_vetoed",
            category="generic_and_unverified",
            provider="resolver",
            expect_match=False,
            expect_overwrite_blocked=True,
            expect_lookup_outcome="doi_rejected",
            expect_check_status="fields_disagree",
            ref_kwargs={
                "bib_id": 35,
                "doi": "10.1000/methods-wrong-author",
                "title": "Methods",
                "authors": "Smith, J.",
                "year": 2020,
                "container": "Nature Methods",
                "volume": "17",
                "first_page": "10",
            },
            resolver_doi=_res_cand(
                "10.1000/methods-wrong-author",
                "Methods",
                [{"given": "Laura", "family": "Vance"}],
                2020,
                container="Nature Methods",
                volume="17",
                first_page="10",
            ),
        ),
        ReplayedCase(
            case_id="generic_03_clean_matching_generic_accepted",
            category="generic_and_unverified",
            provider="crossref",
            expect_match=True,
            expect_score_100=True,
            expect_lookup_outcome="doi_hit",
            expect_check_status="matched",
            ref_kwargs={
                "bib_id": 36,
                "doi": "10.1000/intro-clean",
                "title": "Introduction",
                "authors": "Gross, J. J.",
                "year": 2015,
                "container": "Handbook of Emotion Regulation",
                "volume": "2",
                "first_page": "1",
            },
            crossref_works=_cr_work(
                "10.1000/intro-clean",
                "Introduction",
                [{"given": "James J.", "family": "Gross"}],
                2015,
                container="Handbook of Emotion Regulation",
                volume="2",
                page="1-20",
                work_type="book-chapter",
            ),
        ),
        ReplayedCase(
            case_id="unverified_01_bare_doi_normal_ref",
            category="generic_and_unverified",
            provider="crossref",
            expect_match=False,
            expect_lookup_outcome="doi_unverified",
            expect_check_status="unchecked",
            ref_kwargs={
                "bib_id": 37,
                "doi": "10.1000/bare-normal-ref",
                "title": "",
                "authors": None,
                "year": 2020,
                "container": None,
                "volume": None,
                "first_page": None,
            },
            crossref_works=_cr_work(
                "10.1000/bare-normal-ref",
                "Some Paper Whose Title Was Never Printed",
                [{"given": "A.", "family": "Author"}],
                2020,
            ),
        ),
        ReplayedCase(
            case_id="unverified_02_minimal_registry_stub",
            category="generic_and_unverified",
            provider="resolver",
            expect_match=False,
            expect_lookup_outcome="doi_unverified",
            expect_check_status="unchecked",
            ref_kwargs={
                "bib_id": 38,
                "doi": "10.1000/minimal-stub",
                "title": "A Detailed Printed Reference Title",
                "authors": "Smith, J.",
                "year": 2020,
                "container": "Nature",
                "volume": "580",
                "first_page": "100",
            },
            resolver_doi=_res_cand(
                "10.1000/minimal-stub",
                None,
                [],
                2020,
                container=None,
                volume=None,
                first_page=None,
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# BEFORE simulator (exact committed 61634cea Strategy-1 + consolidate logic)
# ---------------------------------------------------------------------------


def _legacy_consolidate_replace(bib: dict[str, Any], match_dict: dict[str, Any]) -> bool:
    """Exact pre-Phase-2.4 ``consolidate_bibs(..., mode='replace')`` overwrite
    behavior: overwrote ANY disagreeing printed field whenever DOI matched."""
    printed = _doi_key(bib.get("doi"))
    if not printed or _doi_key(match_dict.get("doi")) != printed:
        return False
    overwrote = False
    for field_name in CONSOLIDATABLE_FIELDS:
        if field_name == "doi":
            continue
        cur = bib.get(field_name)
        val = match_dict.get(field_name)
        if cur not in (None, "") and val not in (None, "") and val != cur:
            bib[field_name] = val
            overwrote = True
    return overwrote


def _run_before_case(case: ReplayedCase) -> dict[str, Any]:
    """Replay *case* through the old 61634cea Strategy-1 + consolidation logic."""
    if case.provider == "consolidate_only":
        assert case.injected_match is not None
        bib = dict(case.ref_kwargs)
        overwrote = _legacy_consolidate_replace(bib, case.injected_match)
        return {
            "matched": True,
            "score_100": True,
            "overwrote_wrong_paper": overwrote,
            "search_called_on_404": False,
        }

    if case.is_self_doi:
        year = None
        pub = case.ref_kwargs.get("published")
        if isinstance(pub, str) and len(pub) >= 4 and pub[:4].isdigit():
            year = int(pub[:4])
        cand_year = (
            case.resolver_doi.get("year")
            if case.resolver_doi is not None
            else (
                CrossrefWorkItem.from_raw(case.crossref_works).year
                if isinstance(case.crossref_works, dict)
                else None
            )
        )
        matched = not (year and cand_year and abs(year - cand_year) > 1)
        return {
            "matched": matched,
            "score_100": matched,
            "overwrote_wrong_paper": False,
            "search_called_on_404": False,
        }

    ref_year = case.ref_kwargs.get("year")
    match_dict: dict[str, Any] | None = None
    matched = False
    score_100 = False

    # Old resolver Strategy-1: accepted any lookup_doi with abs(year_diff) <= 1,
    # returned None on abs > 1 with NO on-demand title search.
    if (
        case.provider in ("resolver", "resolver_authoritative", "resolver_fallback")
        and case.resolver_doi is not None
    ):
        cand_year = case.resolver_doi.get("year")
        if not (ref_year and cand_year and abs(ref_year - cand_year) > 1):
            matched = True
            score_100 = True
            m = _build_match_from_candidate(case.resolver_doi, 100.0)
            match_dict = _match_to_export_dict(case.ref_kwargs["bib_id"], "openalex", m)
    # Old Crossref Strategy-1: accepted any works() with abs(year_diff) <= 1,
    # returned None on abs > 1 or 404 with NO search fallthrough.
    if not matched and isinstance(case.crossref_works, dict):
        cr = CrossrefWorkItem.from_raw(case.crossref_works)
        if not (ref_year and cr.year and abs(ref_year - cr.year) > 1):
            matched = True
            score_100 = True
            m = _build_match(cr, 100.0)
            match_dict = _match_to_export_dict(case.ref_kwargs["bib_id"], "crossref", m)

    overwrote = False
    if matched and match_dict is not None and case.expect_overwrite_blocked:
        overwrote = _legacy_consolidate_replace(dict(case.ref_kwargs), match_dict)

    return {
        "matched": matched,
        "score_100": score_100,
        "overwrote_wrong_paper": overwrote,
        "search_called_on_404": False,
    }


def _match_to_export_dict(bib_id: int, service: str, m: ExternalMatch) -> dict[str, Any]:
    return {
        "bib_id": bib_id,
        "service": service,
        "score": (m.score / 100.0) if m.score is not None and m.score > 1.0 else m.score,
        "doi": m.doi,
        "title": m.title,
        "author": [{"given": a.given, "family": a.family} for a in (m.authors or [])],
        "year": m.year,
        "container": m.container,
        "volume": m.volume,
        "issue": m.issue,
        "first_page": m.first_page,
        "last_page": m.last_page,
        "bib_type": m.bib_type,
        "edition": m.edition,
        "publisher": m.publisher,
        "url": m.url,
    }


def _make_ref(ref_kwargs: dict[str, Any]) -> PaperReference:
    base: dict[str, Any] = {
        "bib_id": 1,
        "title": "",
        "first_page": None,
        "volume": None,
        "authors": None,
        "year": None,
        "container": None,
        "doi": None,
    }
    base.update(ref_kwargs)
    return PaperReference(**base)


async def _run_after_case_async(case: ReplayedCase) -> dict[str, Any]:
    """Replay *case* through the live Phase 2.4 implementation."""
    if case.provider == "consolidate_only":
        assert case.injected_match is not None
        bib_before = dict(case.ref_kwargs)
        payload = {
            "bib": [dict(bib_before)],
            "bib_match": [dict(case.injected_match)],
            "extraction": {"warnings": [], "diagnostics": {}},
        }
        modified = consolidate_bibs(payload, mode="replace")
        overwrote = any(
            payload["bib"][0].get(f) != bib_before.get(f)
            for f in CONSOLIDATABLE_FIELDS
            if f != "doi" and bib_before.get(f) not in (None, "")
        )
        return {
            "matched": False,
            "score_100": False,
            "overwrote_wrong_paper": overwrote or modified > 0,
            "search_called_on_404": False,
            "lookup_outcome": None,
            "check_status": None,
            "has_conflicting_diagnostic": False,
        }

    crossref = mock.MagicMock(spec_set=CrossrefClient)
    crossref.enrich_semaphore = asyncio.Semaphore(100)
    crossref.prefetch_works_by_doi = mock.AsyncMock()

    async def cr_works(ids=None, **kwargs):
        if isinstance(case.crossref_works, int):
            req = httpx.Request("GET", f"https://api.crossref.org/works/{ids}")
            raise httpx.HTTPStatusError(
                f"HTTP {case.crossref_works}",
                request=req,
                response=httpx.Response(case.crossref_works, request=req),
            )
        if isinstance(case.crossref_works, dict):
            return {"message": case.crossref_works}
        return {}

    crossref.works = mock.AsyncMock(side_effect=cr_works)
    crossref.search = mock.AsyncMock(return_value={"message": {"items": case.crossref_search}})

    resolver = None
    settings = GlobalSettings(_env_file=None)
    if case.provider in ("resolver", "resolver_authoritative", "resolver_fallback"):
        resolver = mock.AsyncMock()
        resolver.healthy = mock.AsyncMock(return_value=True)
        resolver.lookup_doi = mock.AsyncMock(return_value=case.resolver_doi)
        resolver.search_many = mock.AsyncMock(side_effect=lambda qs, **kw: [[] for _ in qs])

        async def res_search(query, year, limit, *, sources=None, **kwargs):
            if case.provider == "resolver_fallback" and sources == ["openalex"]:
                return list(case.resolver_fallback_search)
            if case.raw_string and query and len(query) > len(case.ref_kwargs.get("title") or ""):
                return list(case.resolver_raw_search)
            return list(case.resolver_search)

        resolver.search = mock.AsyncMock(side_effect=res_search)
        if case.provider == "resolver_authoritative":
            settings = GlobalSettings(
                _env_file=None,
                resolver=ResolverOptions(_env_file=None, authoritative=True, sources=["crossref"]),
            )
        elif case.provider == "resolver_fallback":
            settings = GlobalSettings(
                _env_file=None,
                resolver=ResolverOptions(
                    _env_file=None,
                    authoritative=(case.crossref_works is None),
                    sources=["crossref"],
                    fallback_sources=["openalex"],
                    raw_search=bool(case.raw_string),
                ),
            )

    if case.is_self_doi:
        meta = PaperMetadata(
            doi=case.ref_kwargs["doi"],
            title=case.ref_kwargs["title"],
            published=case.ref_kwargs.get("published"),
        )
        report = await enrich_paper_identity(
            meta,
            crossref_client=crossref,
            resolver_client=resolver,
            settings=settings,
        )
        matched = bool(meta.match)
        score_100 = any(m.score == 100.0 for m in meta.match.values())
        lookup_outcome = report.lookups[0]["outcome"] if report.lookups else None
        return {
            "matched": matched,
            "score_100": score_100,
            "overwrote_wrong_paper": False,
            "search_called_on_404": False,
            "lookup_outcome": lookup_outcome,
            "check_status": None,
            "has_conflicting_diagnostic": False,
        }

    ref = _make_ref(case.ref_kwargs)
    raw_strings = {ref.bib_id: case.raw_string} if case.raw_string else None
    report = await enrich_references(
        [ref],
        crossref_client=crossref,
        resolver_client=resolver,
        settings=settings,
        raw_strings=raw_strings,
    )
    matched = bool(ref.match)
    score_100 = any(m.score == 100.0 for m in ref.match.values())
    status_dict = enrichment_export_status(report)
    if case.registration_agency is not None and status_dict["lookups"]:
        status_dict["lookups"][0]["registration_agency"] = case.registration_agency
    lookup_row = status_dict["lookups"][0] if status_dict["lookups"] else {}

    # Run consolidate(mode="replace") + check_bibs on the exported shape!
    bib_before = {
        "bib_id": ref.bib_id,
        "bib_type": ref.bib_type or "journal_article",
        "doi": ref.doi,
        "title": ref.title,
        "authors": ref.authors,
        "year": ref.year,
        "container": ref.container,
        "volume": ref.volume,
        "first_page": ref.first_page,
        "edition": ref.edition,
    }
    bib_matches = [_match_to_export_dict(ref.bib_id, src.value, m) for src, m in ref.match.items()]
    payload = {
        "bib": [dict(bib_before)],
        "bib_match": bib_matches,
        "extraction": {"warnings": [], "diagnostics": {}, "enrichment": status_dict},
    }
    consolidate_bibs(payload, mode="replace")
    overwrote = any(
        payload["bib"][0].get(f) != bib_before.get(f)
        for f in CONSOLIDATABLE_FIELDS
        if f != "doi" and bib_before.get(f) not in (None, "")
    )
    check_bibs(payload)
    check_status = payload["bib_check"][0]["status"]
    return {
        "matched": matched,
        "score_100": score_100,
        "overwrote_wrong_paper": overwrote if case.expect_overwrite_blocked else False,
        "search_called_on_404": case.crossref_works == 404 and crossref.search.await_count > 0,
        "lookup_outcome": lookup_row.get("outcome"),
        "check_status": check_status,
        "has_conflicting_diagnostic": "conflicting_candidate" in lookup_row,
        "printed_doi_preserved": ref.doi == case.ref_kwargs.get("doi"),
    }


def run_replayed_ab_benchmark() -> dict[str, Any]:
    """Execute the full paired BEFORE vs AFTER replayed evaluation."""
    cases = build_frozen_cases()
    per_case: list[dict[str, Any]] = []

    for case in cases:
        before = _run_before_case(case)
        after = asyncio.run(_run_after_case_async(case))
        per_case.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "provider": case.provider,
                "expect_match": case.expect_match,
                "before": before,
                "after": after,
            }
        )

    def _agg(arm: Literal["before", "after"]) -> dict[str, Any]:
        clean = [r for r in per_case if r["category"] == "clean_doi"]
        self_doi = [r for r in per_case if r["category"] == "self_doi_probe"]
        online_first = [r for r in per_case if r["category"] == "online_first_plus_2yr"]
        wrong = [r for r in per_case if r["category"] == "wrong_paper_doi"]
        collisions = [r for r in per_case if r["category"] == "edition_erratum_collision"]
        doi_404 = [r for r in per_case if r["category"] == "doi_404"]
        gen_clean = [
            r for r in per_case if r["category"] == "generic_and_unverified" and r["expect_match"]
        ]
        gen_bad = [
            r
            for r in per_case
            if r["category"] == "generic_and_unverified"
            and r["case_id"].startswith("generic_")
            and not r["expect_match"]
        ]
        unverified = [r for r in per_case if r["case_id"].startswith("unverified_")]

        false_vetoes = sum(1 for r in clean + gen_clean if not r[arm]["matched"])
        lost_self_doi = sum(1 for r in self_doi if not r[arm]["matched"])
        online_first_recovered = sum(1 for r in online_first if r[arm]["matched"])
        wrong_vetoed = sum(1 for r in wrong if not r[arm]["matched"])
        wrong_overwrites = sum(1 for r in wrong if r[arm]["overwrote_wrong_paper"])
        collision_vetoed = sum(1 for r in collisions if not r[arm]["matched"])
        generic_bad_vetoed = sum(1 for r in gen_bad if not r[arm]["matched"])
        unverified_false_100 = sum(1 for r in unverified if r[arm]["score_100"])
        doi_404_preserved = sum(
            1 for r in doi_404 if not r[arm]["matched"] and not r[arm]["search_called_on_404"]
        )
        correct_decisions = sum(1 for r in per_case if r[arm]["matched"] == r["expect_match"])
        return {
            "total_cases": len(per_case),
            "correct_decisions": correct_decisions,
            "accuracy": round(correct_decisions / len(per_case), 4),
            "clean_doi_matched": sum(1 for r in clean if r[arm]["matched"]),
            "clean_doi_total": len(clean),
            "false_vetoes": false_vetoes,
            "self_doi_matched": sum(1 for r in self_doi if r[arm]["matched"]),
            "self_doi_total": len(self_doi),
            "lost_self_doi_matches": lost_self_doi,
            "online_first_plus_2yr_recovered": online_first_recovered,
            "online_first_plus_2yr_total": len(online_first),
            "wrong_paper_vetoed": wrong_vetoed,
            "wrong_paper_total": len(wrong),
            "wrong_paper_overwrites": wrong_overwrites,
            "wrong_paper_overwrite_block_rate": round(
                (len(wrong) - wrong_overwrites) / len(wrong), 4
            ),
            "edition_erratum_vetoed": collision_vetoed,
            "edition_erratum_total": len(collisions),
            "generic_bad_vetoed": generic_bad_vetoed,
            "generic_bad_total": len(gen_bad),
            "generic_clean_matched": sum(1 for r in gen_clean if r[arm]["matched"]),
            "unverified_false_score_100": unverified_false_100,
            "unverified_total": len(unverified),
            "doi_404_preserved": doi_404_preserved,
            "doi_404_total": len(doi_404),
        }

    return {
        "benchmark": "phase2_4_doi_strategy1_replayed_ab",
        "total_cases": len(per_case),
        "before": _agg("before"),
        "after": _agg("after"),
        "cases": per_case,
    }


def test_replayed_ab_benchmark_meets_all_phase2_4_gates():
    summary = run_replayed_ab_benchmark()
    assert summary["total_cases"] >= 30

    before = summary["before"]
    after = summary["after"]

    # Primary promotion gates (Opus + Astra):
    assert after["false_vetoes"] == 0
    assert after["lost_self_doi_matches"] == 0
    assert after["wrong_paper_overwrites"] == 0
    assert after["wrong_paper_overwrite_block_rate"] == 1.0
    assert after["wrong_paper_vetoed"] == after["wrong_paper_total"]
    assert after["online_first_plus_2yr_recovered"] == after["online_first_plus_2yr_total"]
    assert after["edition_erratum_vetoed"] == after["edition_erratum_total"]
    assert after["generic_bad_vetoed"] == after["generic_bad_total"]
    assert after["generic_clean_matched"] == 1
    assert after["unverified_false_score_100"] == 0
    assert after["doi_404_preserved"] == after["doi_404_total"]
    assert after["correct_decisions"] == after["total_cases"]

    # Confirm BEFORE actually exhibited the audited defects that AFTER fixes:
    assert before["online_first_plus_2yr_recovered"] == 0
    assert before["wrong_paper_overwrites"] == before["wrong_paper_total"]
    assert before["unverified_false_score_100"] == before["unverified_total"]
    assert after["correct_decisions"] > before["correct_decisions"]


def test_every_replayed_case_expectations_and_diagnostics():
    cases = build_frozen_cases()
    for case in cases:
        res = asyncio.run(_run_after_case_async(case))
        assert res["matched"] is case.expect_match, f"{case.case_id}: {res}"
        if case.expect_score_100:
            assert res["score_100"] is True, f"{case.case_id}: expected score=100.0"
        if case.expect_overwrite_blocked:
            assert res["overwrote_wrong_paper"] is False, f"{case.case_id}: overwrote printed field"
        if case.expect_lookup_outcome is not None:
            assert res["lookup_outcome"] == case.expect_lookup_outcome, f"{case.case_id}: {res}"
        if case.expect_check_status is not None:
            assert res["check_status"] == case.expect_check_status, f"{case.case_id}: {res}"
        if case.expect_conflicting_diagnostic:
            assert res["has_conflicting_diagnostic"] is True, (
                f"{case.case_id}: expected conflicting_candidate diagnostic"
            )
        if not case.is_self_doi and case.provider != "consolidate_only":
            assert res["printed_doi_preserved"] is True, f"{case.case_id}: printed DOI mutated"

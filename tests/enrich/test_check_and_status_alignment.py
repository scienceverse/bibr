"""Alignment between references.py lookup reporting, EnrichmentExport status, and check.py."""

from __future__ import annotations

import asyncio
from unittest import mock

import httpx

from bibr.clients.crossref import CrossrefClient
from bibr.enrich.check import LOOKUP_OUTCOMES as CHECK_LOOKUP_OUTCOMES
from bibr.enrich.check import check_bibs
from bibr.enrich.references import (
    LOOKUP_OUTCOMES as REF_LOOKUP_OUTCOMES,
)
from bibr.enrich.references import (
    enrich_references,
    enrichment_export_status,
)
from bibr.paper import PaperReference


def _mock_crossref():
    client = mock.MagicMock(spec_set=CrossrefClient)
    client.enrich_semaphore = asyncio.Semaphore(100)
    client.prefetch_works_by_doi = mock.AsyncMock()
    return client


def test_every_reference_lookup_outcome_is_recognized_by_check_py():
    assert set(REF_LOOKUP_OUTCOMES) <= set(CHECK_LOOKUP_OUTCOMES)


def test_check_bibs_aligns_vetoed_404_rate_limited_and_unverified_statuses():
    data = {
        "bib": [
            {
                "bib_id": 1,
                "bib_type": "journal_article",
                "doi": "10.1000/wrong-same-year",
                "title": "Neural Correlates of Working Memory",
                "authors": "Smith, J.",
                "year": 2020,
            },
            {
                "bib_id": 2,
                "bib_type": "journal_article",
                "doi": "10.1000/missing",
                "title": "A Missing Paper",
                "authors": "Doe, A.",
                "year": 2021,
            },
            {
                "bib_id": 3,
                "bib_type": "journal_article",
                "doi": "10.1000/rate-limited",
                "title": "A Rate Limited Paper",
                "authors": "Roe, R.",
                "year": 2022,
            },
            {
                "bib_id": 4,
                "bib_type": "journal_article",
                "doi": "10.1000/bare",
                "title": "",
                "authors": None,
                "year": 2020,
            },
            {
                "bib_id": 5,
                "bib_type": "journal_article",
                "doi": None,
                "title": "Not In Crossref Anywhere",
                "authors": "Poe, E.",
                "year": 2019,
            },
            {
                "bib_id": 6,
                "bib_type": "book",
                "doi": "10.4324/9780203771587",
                "title": "Statistical power analysis for the behavioral sciences",
                "authors": "Cohen, J.",
                "year": 1988,
            },
        ],
        "bib_match": [],
        "extraction": {
            "enrichment": {
                "complete": False,
                "refs_enriched": 0,
                "refs_total": 6,
                "lookups": [
                    {
                        "bib_id": 1,
                        "outcome": "doi_rejected",
                        "reason": "title_and_author_mismatch",
                        "record_doi": "10.1000/wrong-same-year",
                        "record_title": "Macroeconomic Carbon Pricing Models",
                        "record_year": 2020,
                        "record_authors": ["Jones"],
                    },
                    {"bib_id": 2, "outcome": "doi_404", "registration_agency": "none"},
                    {"bib_id": 3, "outcome": "rate_limited"},
                    {
                        "bib_id": 4,
                        "outcome": "doi_unverified",
                        "reason": "insufficient_evidence",
                    },
                    {"bib_id": 5, "outcome": "clean_miss"},
                    {
                        "bib_id": 6,
                        "outcome": "doi_rejected",
                        "record_year": 2013,
                        "record_title": "Statistical Power Analysis for the Behavioral Sciences",
                        "record_bib_type": "book",
                    },
                ],
            }
        },
    }

    report = check_bibs(data)
    by_id = {row["bib_id"]: row for row in data["bib_check"]}

    # 1: Same-year wrong-paper veto -> fields_disagree with doi+title+author major notes,
    #    and NO bogus year note since both printed and record years are 2020.
    assert by_id[1]["status"] == "fields_disagree"
    note_fields_1 = {(n["field"], n["severity"]) for n in by_id[1]["notes"]}
    assert ("doi", "major") in note_fields_1
    assert ("title", "major") in note_fields_1
    assert ("author", "major") in note_fields_1
    assert all(n["field"] != "year" for n in by_id[1]["notes"])

    # 2: Unregistered DOI 404 -> doi_unregistered.
    assert by_id[2]["status"] == "doi_unregistered"
    assert by_id[2]["notes"][0]["field"] == "doi"

    # 3: Rate-limited -> unchecked (never misclassified as not_found).
    assert by_id[3]["status"] == "unchecked"
    assert by_id[3]["notes"] == []

    # 4: Unverified bare DOI -> unchecked (never matched or not_found).
    assert by_id[4]["status"] == "unchecked"
    assert by_id[4]["notes"] == []

    # 5: Clean miss -> not_found.
    assert by_id[5]["status"] == "not_found"

    # 6: Book edition reprint -> fields_disagree with minor year note only.
    assert by_id[6]["status"] == "fields_disagree"
    assert by_id[6]["notes"] == [
        {"field": "year", "printed": "1988", "record": "2013", "severity": "minor"}
    ]
    assert report.statuses["fields_disagree"] == 2
    assert report.statuses["doi_unregistered"] == 1
    assert report.statuses["unchecked"] == 2
    assert report.statuses["not_found"] == 1


def test_enrichment_report_lookups_feed_check_bibs_end_to_end():
    refs = [
        PaperReference(
            bib_id=1,
            title="Attention Mechanisms in Clinical Triage",
            authors="Smith, J.",
            year=2020,
            doi="10.1000/ok",
            container="Nature Medicine",
            volume="26",
            first_page="10",
        ),
        PaperReference(
            bib_id=2,
            title="Neural Correlates of Spatial Working Memory",
            authors="Smith, J.",
            year=2020,
            doi="10.1000/wrong",
            container="Nature",
            volume="580",
            first_page="50",
        ),
        PaperReference(
            bib_id=3,
            title="",
            authors=None,
            year=2020,
            doi="10.1000/bare",
            container=None,
            volume=None,
            first_page=None,
        ),
        PaperReference(
            bib_id=4,
            title="Missing Paper With Explicit 404 DOI",
            authors="Doe, A.",
            year=2021,
            doi="10.1000/missing",
            container=None,
            volume=None,
            first_page=None,
        ),
        PaperReference(
            bib_id=5,
            title="Rate Limited Reference Lookup Entry",
            authors="Roe, R.",
            year=2022,
            doi="10.1000/rl",
            container=None,
            volume=None,
            first_page=None,
        ),
    ]

    async def works(ids=None, **kwargs):
        if ids == "10.1000/ok":
            return {
                "message": {
                    "DOI": "10.1000/ok",
                    "title": ["Attention Mechanisms in Clinical Triage"],
                    "author": [{"given": "J.", "family": "Smith"}],
                    "issued": {"date-parts": [[2020]]},
                    "type": "journal-article",
                }
            }
        if ids == "10.1000/wrong":
            return {
                "message": {
                    "DOI": "10.1000/wrong",
                    "title": ["Economic Impacts of Carbon Pricing"],
                    "author": [{"given": "M.", "family": "Jones"}],
                    "issued": {"date-parts": [[2020]]},
                    "type": "journal-article",
                }
            }
        if ids == "10.1000/bare":
            return {
                "message": {
                    "DOI": "10.1000/bare",
                    "title": ["Some Unverified Paper"],
                    "author": [{"given": "A.", "family": "Author"}],
                    "issued": {"date-parts": [[2020]]},
                    "type": "journal-article",
                }
            }
        if ids == "10.1000/missing":
            req = httpx.Request("GET", "https://api.crossref.org/works/10.1000/missing")
            raise httpx.HTTPStatusError(
                "404", request=req, response=httpx.Response(404, request=req)
            )
        req = httpx.Request("GET", "https://api.crossref.org/works/10.1000/rl")
        raise httpx.HTTPStatusError("429", request=req, response=httpx.Response(429, request=req))

    async def search(query="", **kwargs):
        if "Rate Limited" in query:
            req = httpx.Request("GET", "https://api.crossref.org/works")
            raise httpx.HTTPStatusError(
                "429", request=req, response=httpx.Response(429, request=req)
            )
        return {"message": {"items": []}}

    client = _mock_crossref()
    client.works = mock.AsyncMock(side_effect=works)
    client.search = mock.AsyncMock(side_effect=search)

    report = asyncio.run(enrich_references(refs, crossref_client=client))
    status = enrichment_export_status(report)

    assert status["refs_total"] == 5
    assert status["refs_enriched"] == 1
    assert status["complete"] is False
    outcomes = {row["bib_id"]: row["outcome"] for row in status["lookups"]}
    assert outcomes == {
        1: "doi_hit",
        2: "doi_rejected",
        3: "doi_unverified",
        4: "doi_404",
        5: "rate_limited",
    }

    payload = {
        "bib": [
            {
                "bib_id": r.bib_id,
                "title": r.title,
                "authors": r.authors,
                "year": r.year,
                "doi": r.doi,
                "bib_type": "journal_article",
            }
            for r in refs
        ],
        "bib_match": [
            {
                "bib_id": r.bib_id,
                "service": src.value,
                "score": (m.score or 0.0) / 100.0,
                "doi": m.doi,
                "title": m.title,
                "author": [{"family": a.family, "given": a.given} for a in (m.authors or [])],
                "year": m.year,
            }
            for r in refs
            for src, m in r.match.items()
        ],
        "extraction": {"enrichment": status, "diagnostics": {}},
    }
    check_bibs(payload)
    statuses = {row["bib_id"]: row["status"] for row in payload["bib_check"]}
    assert statuses == {
        1: "matched",
        2: "fields_disagree",
        3: "unchecked",
        4: "unchecked",  # registration_agency is None until doi.org confirms unregistered
        5: "unchecked",
    }

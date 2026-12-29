"""Tests for reference consolidation (bib_match → bib merge)."""

import pytest

from bibr.enrich.consolidate import consolidate_bibs


def _data(bib=None, bib_match=None):
    return {
        "bib": bib or [],
        "bib_match": bib_match or [],
        "extraction": {"warnings": [], "diagnostics": {}},
    }


def _taken(data) -> dict[int, list[str]]:
    """The consolidation receipt, ``{bib_id: fields}``; bib rows never carry it."""
    assert all("consolidated_fields" not in row for row in data["bib"])
    diagnostics = (data.get("extraction") or {}).get("diagnostics") or {}
    return {row["bib_id"]: row["fields"] for row in diagnostics.get("consolidation") or []}


def test_fill_fills_empty_fields_only():
    data = _data(
        bib=[{"bib_id": 1, "title": "Printed Title", "doi": None, "volume": ""}],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "doi": "10.1/x",
                "title": "External Title",
                "volume": "12",
            }
        ],
    )
    n = consolidate_bibs(data, mode="fill")
    assert n == 1
    row = data["bib"][0]
    assert row["doi"] == "10.1/x"  # was None → filled
    assert row["volume"] == "12"  # was "" → filled
    assert row["title"] == "Printed Title"  # printed value kept
    assert _taken(data) == {1: ["doi", "volume"]}


def test_replace_overwrites_disagreeing_fields():
    data = _data(
        bib=[{"bib_id": 1, "title": "Attention is al you need", "doi": "10.1/x"}],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "title": "Attention is all you need",
                "doi": "10.1/x",
            }
        ],
    )
    n = consolidate_bibs(data, mode="replace")
    assert n == 1
    assert data["bib"][0]["title"] == "Attention is all you need"
    # doi agreed — not listed as consolidated
    assert _taken(data) == {1: ["title"]}


def test_replace_keeps_printed_fields_against_a_search_match():
    # A bibliographic-search hit for another work (different DOI): it may fill
    # gaps, but must not rewrite what the paper printed — DOI included.
    data = _data(
        bib=[{"bib_id": 1, "doi": "10.1/printed", "volume": "12", "issue": None}],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "score": 100.0,
                "doi": "10.1/other",
                "volume": "13",
                "issue": "2",
            }
        ],
    )
    n = consolidate_bibs(data, mode="replace")
    assert n == 1
    row = data["bib"][0]
    assert row["doi"] == "10.1/printed"
    assert row["volume"] == "12"
    assert row["issue"] == "2"
    assert _taken(data) == {1: ["issue"]}


def test_replace_only_fills_when_no_doi_was_printed():
    data = _data(
        bib=[{"bib_id": 1, "doi": None, "title": "Printed Title", "volume": "12"}],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "doi": "10.1/x",
                "title": "External Title",
                "volume": "13",
            }
        ],
    )
    consolidate_bibs(data, mode="replace")
    row = data["bib"][0]
    assert row["doi"] == "10.1/x"
    assert row["title"] == "Printed Title"
    assert row["volume"] == "12"
    assert _taken(data) == {1: ["doi"]}


@pytest.mark.parametrize("first_mode", ["fill", "replace"])
def test_repeated_replace_only_trusts_the_printed_doi_per_reference(first_mode):
    printed = {
        "title": "The influence of weather on the growth of trees",
        "volume": "12",
        "year": 2019,
        "year_suffix": "a",
        "published_date": "2019-05",
    }
    data = _data(
        bib=[{"bib_id": 1, **printed}, {"bib_id": 2, "doi": "10.1234/printed", **printed}],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "doi": "10.1234/near",
                "title": "The influence of weather on the growth of tree species",
                "volume": "13",
                "year": 2020,
            },
            {"bib_id": 2, "service": "crossref", "score": 1.0, "doi": "10.1234/printed"},
        ],
    )
    assert consolidate_bibs(data, first_mode) == 1
    data["bib_match"][0]["issue"] = "2"
    data["bib_match"][1]["volume"] = "14"
    assert consolidate_bibs(data, "replace") == 2
    assert data["bib"][0] == {"bib_id": 1, **printed, "doi": "10.1234/near", "issue": "2"}
    assert data["bib"][1]["volume"] == "14"
    assert _taken(data) == {1: ["doi", "issue"], 2: ["volume"]}
    assert consolidate_bibs(data, "replace") == 0


def test_normalizing_a_printed_doi_alone_keeps_it_printed_on_replay():
    data = _data(
        bib=[{"bib_id": 1, "doi": "https://doi.org/10.1037/ABC.123", "volume": "1"}],
        bib_match=[{"bib_id": 1, "service": "crossref", "score": 1.0, "doi": "10.1037/abc.123"}],
    )
    assert consolidate_bibs(data, "replace") == 1
    assert data["bib"][0]["doi"] == "10.1037/abc.123"
    assert _taken(data) == {}
    data["bib_match"][0]["volume"] = "2"
    assert consolidate_bibs(data, "replace") == 1
    assert data["bib"][0]["volume"] == "2"
    assert _taken(data) == {1: ["volume"]}


def test_replace_matches_the_printed_doi_case_and_prefix_insensitively():
    data = _data(
        bib=[{"bib_id": 1, "doi": "https://doi.org/10.1037/ABC.123", "volume": "1"}],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "score": 1.0,
                "doi": "10.1037/abc.123",
                "volume": "2",
            }
        ],
    )
    consolidate_bibs(data, mode="replace")
    row = data["bib"][0]
    assert row["volume"] == "2"
    assert row["doi"] == "10.1037/abc.123"


def test_replace_overwrites_from_the_match_carrying_the_printed_doi():
    # The higher-precedence Crossref row is a search hit for another work; the
    # lower-precedence row carries the printed DOI and is the one to trust.
    data = _data(
        bib=[{"bib_id": 1, "doi": "10.1/printed", "volume": "12"}],
        bib_match=[
            {"bib_id": 1, "service": "crossref", "doi": "10.1/other", "volume": "99"},
            {
                "bib_id": 1,
                "service": "someday-openalex",
                "score": 1.0,
                "doi": "10.1/printed",
                "volume": "13",
            },
        ],
    )
    consolidate_bibs(data, mode="replace")
    assert data["bib"][0]["volume"] == "13"


def test_unmatched_rows_untouched_and_unmarked():
    data = _data(
        bib=[{"bib_id": 1, "doi": None}, {"bib_id": 2, "doi": None}],
        bib_match=[{"bib_id": 1, "service": "crossref", "doi": "10.1/x"}],
    )
    n = consolidate_bibs(data, mode="fill")
    assert n == 1
    assert data["bib"][1]["doi"] is None
    assert _taken(data) == {1: ["doi"]}


def test_repeated_consolidation_unions_the_receipt():
    data = _data(
        bib=[{"bib_id": 1, "doi": None, "volume": None}],
        bib_match=[{"bib_id": 1, "service": "crossref", "doi": "10.1/x"}],
    )
    consolidate_bibs(data, mode="fill")
    data["bib_match"].append({"bib_id": 1, "service": "crossref", "volume": "4"})
    consolidate_bibs(data, mode="fill")
    assert _taken(data) == {1: ["doi", "volume"]}


def test_consolidation_without_an_extraction_block_records_nothing():
    """A Paper exported outside the pipeline has nowhere to keep the receipt;
    the merge still happens and nothing leaks onto the bib rows."""
    data = {
        "bib": [{"bib_id": 1, "doi": None}],
        "bib_match": [{"bib_id": 1, "service": "crossref", "doi": "10.1/x"}],
    }
    assert consolidate_bibs(data, mode="fill") == 1
    assert data["bib"][0] == {"bib_id": 1, "doi": "10.1/x"}
    assert "extraction" not in data


def test_replace_without_an_extraction_block_can_only_fill():
    data = {
        "bib": [{"bib_id": 1, "title": "Printed"}],
        "bib_match": [
            {"bib_id": 1, "service": "crossref", "doi": "10.1234/x", "title": "From record"}
        ],
    }
    assert consolidate_bibs(data, "replace") == 1
    assert consolidate_bibs(data, "replace") == 0
    assert data["bib"] == [{"bib_id": 1, "doi": "10.1234/x", "title": "Printed"}]
    assert "extraction" not in data


def test_authors_and_editors_never_consolidated():
    data = _data(
        bib=[{"bib_id": 1, "authors": None, "editors": None}],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "authors": [{"given": "A", "family": "B"}],
                "editors": [{"given": "C", "family": "D"}],
            }
        ],
    )
    consolidate_bibs(data, mode="replace")
    assert data["bib"][0]["authors"] is None
    assert data["bib"][0]["editors"] is None


def test_service_precedence_prefers_crossref():
    data = _data(
        bib=[{"bib_id": 1, "doi": None}],
        bib_match=[
            {"bib_id": 1, "service": "someday-openalex", "doi": "10.1/other"},
            {"bib_id": 1, "service": "crossref", "doi": "10.1/crossref"},
        ],
    )
    consolidate_bibs(data, mode="fill")
    assert data["bib"][0]["doi"] == "10.1/crossref"


def test_invalid_mode_raises():
    with pytest.raises(ValueError, match="mode"):
        consolidate_bibs(_data(), mode="merge")


def test_no_matches_is_noop():
    data = _data(bib=[{"bib_id": 1, "doi": None}])
    assert consolidate_bibs(data, mode="fill") == 0


def test_fill_missing_key_in_bib():
    data = _data(
        bib=[{"bib_id": 1}],  # no "doi" key at all
        bib_match=[{"bib_id": 1, "service": "crossref", "doi": "10.1/x"}],
    )
    consolidate_bibs(data, mode="fill")
    assert data["bib"][0]["doi"] == "10.1/x"


def test_replace_year_reconciles_orphaned_year_suffix():
    # "Smith (2005a)" whose printed DOI names a 2007 work: once `year` is
    # overwritten the printed disambiguator no longer describes the row, so it
    # must not be left orphaned as a stale "a".
    data = _data(
        bib=[
            {"bib_id": 1, "year": 2005, "year_suffix": "a", "is_in_press": False, "doi": "10.1/x"}
        ],
        bib_match=[
            {"bib_id": 1, "service": "crossref", "score": 1.0, "year": 2007, "doi": "10.1/x"}
        ],
    )
    consolidate_bibs(data, mode="replace")
    row = data["bib"][0]
    assert row["year"] == 2007
    assert row["year_suffix"] is None


def test_fill_year_clears_stale_in_press_flag():
    # In-press ref (year exported as None, is_in_press True) matched to a
    # now-published work: a concrete consolidated year means it is no longer
    # "in press", so the flag must reconcile rather than contradict the year.
    data = _data(
        bib=[{"bib_id": 1, "year": None, "year_suffix": None, "is_in_press": True}],
        bib_match=[{"bib_id": 1, "service": "crossref", "year": 2020}],
    )
    consolidate_bibs(data, mode="fill")
    row = data["bib"][0]
    assert row["year"] == 2020
    assert row["is_in_press"] is False


def test_year_companions_untouched_when_year_not_consolidated():
    # Guard: if `year` itself isn't taken from a match, the companions stay.
    data = _data(
        bib=[{"bib_id": 1, "year": 2005, "year_suffix": "a", "is_in_press": False, "doi": None}],
        bib_match=[{"bib_id": 1, "service": "crossref", "year": 2005, "doi": "10.1/x"}],
    )
    consolidate_bibs(data, mode="replace")
    row = data["bib"][0]
    assert row["year_suffix"] == "a"  # year agreed → suffix still valid
    assert row["doi"] == "10.1/x"


# --- setting / RunConfig / export hook ---------------------------------------

import asyncio
from pathlib import Path
from types import SimpleNamespace


def test_crossref_consolidate_setting():
    from pydantic import ValidationError

    from bibr.config import CrossrefOptions

    assert CrossrefOptions().consolidate == "off"
    assert CrossrefOptions(consolidate="FILL").consolidate == "fill"
    with pytest.raises(ValidationError):
        CrossrefOptions(consolidate="merge")


def test_local_pipeline_consolidate_kwarg():
    from bibr.local.pipeline import LocalPipeline

    pipe = LocalPipeline(llm_backend="cloud", consolidate="replace")
    assert pipe._config.consolidate == "replace"
    assert LocalPipeline(llm_backend="cloud")._config.consolidate is None


class _FakePaper:
    def __init__(self, data):
        self._data = data
        self.processing_warnings = []
        self.llm_usage_labels = {}
        self.llm_trace = []
        self.text_quality = None
        self.metadata = None
        self.extraction = None

    def export_to_json(self, *, include_regions=False, include_region_meta=False):
        return self._data


class _Prog:
    def stage_start(self, name):
        pass

    def stage_end(self, name):
        pass


def _run_export(data, config, *, settings=None):
    from bibr.config import GlobalSettings
    from bibr.pipeline.stages.export import ExportStage

    def _fail(*a, **k):
        raise AssertionError(f"export errored: {a} {k}")

    fs = SimpleNamespace(
        paper=_FakePaper(data),
        warnings=[],
        result_json=None,
        path=Path("x.pdf"),
        free_all=lambda: None,
        set_error=_fail,
    )
    ctx = SimpleNamespace(
        progress=_Prog(),
        config=config,
        settings=settings or GlobalSettings(),
        alive=lambda: [fs],
    )
    asyncio.run(ExportStage().run(ctx))
    return fs.result_json


def _exportable(bib_match=None):
    return {
        "bib": [{"bib_id": 1, "doi": None}],
        "bib_match": bib_match if bib_match is not None else [],
        "extraction": {"warnings": []},
    }


def test_export_hook_consolidates_when_runconfig_set():
    from bibr.pipeline.context import RunConfig

    data = _exportable(
        bib_match=[{"bib_id": 1, "service": "crossref", "doi": "10.1/x", "volume": "13"}]
    )
    data["bib"][0]["volume"] = "12"
    out = _run_export(data, RunConfig(consolidate="fill"))
    assert out["bib"][0]["doi"] == "10.1/x"
    assert _taken(out) == {1: ["doi"]}
    assert consolidate_bibs(out, mode="replace") == 0
    assert out["bib"][0]["volume"] == "12"


def test_export_hook_falls_back_to_settings():
    from bibr.config import GlobalSettings
    from bibr.pipeline.context import RunConfig

    settings = GlobalSettings()
    settings.crossref.consolidate = "fill"
    data = _exportable(bib_match=[{"bib_id": 1, "service": "crossref", "doi": "10.1/x"}])
    out = _run_export(data, RunConfig(), settings=settings)  # consolidate=None → settings
    assert _taken(out) == {1: ["doi"]}


def test_export_hook_off_by_default():
    from bibr.pipeline.context import RunConfig

    data = _exportable(bib_match=[{"bib_id": 1, "service": "crossref", "doi": "10.1/x"}])
    out = _run_export(data, RunConfig())
    assert out["bib"][0]["doi"] is None
    assert _taken(out) == {}


def test_export_hook_warns_when_crossref_disabled():
    from bibr.pipeline.context import RunConfig

    data = _exportable(bib_match=[])
    out = _run_export(data, RunConfig(consolidate="fill", crossref=False))
    assert out["extraction"]["warnings"] == [
        {
            "code": "CONSOLIDATE_WITHOUT_ENRICHMENT",
            "message": "consolidate enabled but Crossref enrichment is off — no matches to merge",
        }
    ]


def test_fill_takes_the_iso_date_and_keeps_the_printed_one():
    data = _data(
        bib=[{"bib_id": 1, "date": "Spring 2019", "published_date": None, "year": None}],
        bib_match=[
            {"bib_id": 1, "service": "crossref", "published_date": "2019-04-02", "year": 2019}
        ],
    )
    consolidate_bibs(data, mode="fill")
    row = data["bib"][0]
    assert row["date"] == "Spring 2019"  # printed, never overwritten
    assert row["published_date"] == "2019-04-02"
    assert row["year"] == 2019
    assert _taken(data) == {1: ["year", "published_date"]}


def test_a_taken_year_carries_published_date_with_it():
    # The record dates the work only by year: published_date follows the year
    # instead of keeping a printed date the year now contradicts.
    data = _data(
        bib=[{"bib_id": 1, "doi": "10.1234/x", "year": 2006, "published_date": "2006"}],
        bib_match=[
            {"bib_id": 1, "service": "crossref", "score": 1.0, "doi": "10.1234/x", "year": 2007}
        ],
    )
    consolidate_bibs(data, mode="replace")
    row = data["bib"][0]
    assert (row["year"], row["published_date"]) == (2007, "2007")
    assert _taken(data) == {1: ["year", "published_date"]}


@pytest.mark.parametrize("mode", ["fill", "replace"])
def test_a_search_match_never_rewrites_a_printed_date_for_a_taken_year(mode):
    # The printed entry dates the work May 2019 but lost its year; filling the
    # year from the match must not overwrite what the entry printed.
    data = _data(
        bib=[{"bib_id": 1, "date": "May 2019", "published_date": "2019-05", "year": None}],
        bib_match=[
            {"bib_id": 1, "service": "crossref", "year": 2020, "published_date": "2020-01-15"}
        ],
    )
    consolidate_bibs(data, mode=mode)
    row = data["bib"][0]
    assert (row["year"], row["published_date"], row["date"]) == (2020, "2019-05", "May 2019")
    assert _taken(data) == {1: ["year"]}


def test_fill_gives_a_year_only_record_its_year_as_the_date():
    data = _data(
        bib=[{"bib_id": 1, "published_date": None, "year": None}],
        bib_match=[{"bib_id": 1, "service": "crossref", "year": 2020, "published_date": None}],
    )
    consolidate_bibs(data, mode="fill")
    row = data["bib"][0]
    assert (row["year"], row["published_date"]) == (2020, "2020")


def test_replace_keeps_a_printed_type_over_a_catch_all_match():
    """Crossref types outside the BibType vocabulary map to "other"; a same-DOI
    match carrying it must not overwrite a printed "book"."""
    data = _data(
        bib=[{"bib_id": 1, "bib_type": "book", "doi": "10.1017/cbo9780511809071"}],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "doi": "10.1017/cbo9780511809071",
                "bib_type": "other",
            }
        ],
    )
    assert consolidate_bibs(data, mode="replace") == 0
    assert data["bib"][0]["bib_type"] == "book"


def test_a_catch_all_type_still_fills_a_missing_one():
    data = _data(
        bib=[{"bib_id": 1, "bib_type": None, "doi": "10.1/x"}],
        bib_match=[{"bib_id": 1, "service": "crossref", "doi": "10.1/x", "bib_type": "other"}],
    )
    assert consolidate_bibs(data, mode="fill") == 1
    assert data["bib"][0]["bib_type"] == "other"


def test_replace_blocks_wrong_paper_doi_match_from_overwriting_printed_fields():
    """Even when bib_match carries the exact same DOI and score=1.0, a match
    whose title/author points to a different paper must NOT overwrite printed
    fields in mode='replace'."""
    data = _data(
        bib=[
            {
                "bib_id": 1,
                "doi": "10.1000/typo",
                "title": "Neural Correlates of Spatial Working Memory",
                "authors": "Smith, J., & Doe, A.",
                "year": 2020,
                "container": "Journal of Neuroscience",
                "volume": "40",
                "first_page": "100",
            }
        ],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "score": 1.0,
                "doi": "10.1000/typo",
                "title": "Macroeconomic Effects of Carbon Pricing in Europe",
                "author": [{"given": "Maria", "family": "Jones"}],
                "year": 2020,
                "container": "American Economic Review",
                "volume": "110",
                "first_page": "500",
            }
        ],
    )
    assert consolidate_bibs(data, mode="replace") == 0
    row = data["bib"][0]
    assert row["title"] == "Neural Correlates of Spatial Working Memory"
    assert row["container"] == "Journal of Neuroscience"
    assert row["volume"] == "40"
    assert row["first_page"] == "100"
    assert _taken(data) == {}


def test_replace_blocks_unverified_low_score_and_lookup_vetoed_doi_matches():
    """Unverified (low-score or lookup-flagged) and vetoed DOI matches must
    not destructively overwrite printed fields in mode='replace'."""
    data = {
        "bib": [
            {
                "bib_id": 1,
                "doi": "10.1000/unverified",
                "title": "Printed Bare Title",
                "volume": "12",
            },
            {
                "bib_id": 2,
                "doi": "10.1000/vetoed",
                "title": "Printed Vetoed Title",
                "volume": "14",
                "issue": None,
            },
            {
                "bib_id": 3,
                "doi": "10.1000/lowscore",
                "title": "Printed Low Score Title",
                "volume": "16",
            },
        ],
        "bib_match": [
            {
                "bib_id": 1,
                "service": "crossref",
                "score": 1.0,
                "doi": "10.1000/unverified",
                "title": "Printed Bare Title",
                "volume": "99",
            },
            {
                "bib_id": 2,
                "service": "crossref",
                "score": 1.0,
                "doi": "10.1000/vetoed",
                "title": "Printed Vetoed Title",
                "volume": "88",
                "issue": "7",
            },
            {
                "bib_id": 3,
                "service": "crossref",
                "score": 0.5,
                "doi": "10.1000/lowscore",
                "title": "Printed Low Score Title",
                "volume": "77",
            },
        ],
        "extraction": {
            "warnings": [],
            "diagnostics": {},
            "enrichment": {
                "complete": True,
                "refs_enriched": 3,
                "refs_total": 3,
                "lookups": [
                    {"bib_id": 1, "outcome": "doi_unverified"},
                    {"bib_id": 2, "outcome": "doi_rejected", "record_doi": "10.1000/vetoed"},
                    {"bib_id": 3, "outcome": "doi_hit"},
                ],
            },
        },
    }
    assert consolidate_bibs(data, mode="replace") == 0
    assert data["bib"][0]["volume"] == "12"
    assert data["bib"][1]["volume"] == "14"
    assert data["bib"][1]["issue"] is None  # vetoed DOI record cannot even fill gaps
    assert data["bib"][2]["volume"] == "16"
    assert _taken(data) == {}


def test_replace_blocks_erratum_and_edition_collision_same_doi():
    data = _data(
        bib=[
            {
                "bib_id": 1,
                "doi": "10.1000/erratum",
                "title": "Defaults and donation decisions in the transplant setting",
                "volume": "10",
            },
            {
                "bib_id": 2,
                "doi": "10.1000/edition",
                "title": "Statistical Methods for Psychology",
                "edition": "2nd ed.",
                "volume": "1",
            },
        ],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "score": 1.0,
                "doi": "10.1000/erratum",
                "title": "Erratum: Defaults and donation decisions in the transplant setting",
                "volume": "11",
            },
            {
                "bib_id": 2,
                "service": "crossref",
                "score": 1.0,
                "doi": "10.1000/edition",
                "title": "Statistical Methods for Psychology (5th Edition)",
                "volume": "5",
            },
        ],
    )
    assert consolidate_bibs(data, mode="replace") == 0
    assert data["bib"][0]["volume"] == "10"
    assert data["bib"][1]["volume"] == "1"


def test_replace_blocks_scoreless_same_doi_match_without_identity_corroboration():
    """A schema-valid same-DOI match with score=None (or omitted) and no
    corroborating title/author fields must NOT overwrite printed volume, page,
    or year in mode='replace' (while still filling empty gaps)."""
    data = _data(
        bib=[
            {
                "bib_id": 1,
                "doi": "10.1000/bare",
                "title": "Printed Cognitive Study",
                "authors": "Smith, J.",
                "volume": "12",
                "first_page": "100",
                "last_page": "115",
                "year": 2020,
                "issue": None,
            },
            {
                "bib_id": 2,
                "doi": "10.1000/omitted-score",
                "volume": "8",
                "first_page": "42",
                "year": 2019,
            },
        ],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "score": None,
                "doi": "10.1000/bare",
                "volume": "99",
                "first_page": "999",
                "last_page": "1005",
                "year": 2021,
                "issue": "4",
            },
            {
                "bib_id": 2,
                "service": "crossref",
                "doi": "10.1000/omitted-score",
                "volume": "77",
                "first_page": "777",
                "year": 2020,
            },
        ],
    )
    assert consolidate_bibs(data, mode="replace") == 1
    row1, row2 = data["bib"]
    # Printed fields preserved despite matching DOI
    assert row1["volume"] == "12"
    assert row1["first_page"] == "100"
    assert row1["last_page"] == "115"
    assert row1["year"] == 2020
    # Empty gap can still be filled
    assert row1["issue"] == "4"
    assert row2["volume"] == "8"
    assert row2["first_page"] == "42"
    assert row2["year"] == 2019
    assert _taken(data) == {1: ["issue"]}


def test_replace_allows_scoreless_same_doi_match_when_author_or_title_corroborates():
    data = _data(
        bib=[
            {
                "bib_id": 1,
                "doi": "10.1000/auth-ok",
                "authors": "Smith, J., & Doe, A.",
                "volume": "12",
                "year": 2020,
            }
        ],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "score": None,
                "doi": "10.1000/auth-ok",
                "author": [{"given": "John", "family": "Smith"}],
                "volume": "13",
                "year": 2020,
            }
        ],
    )
    assert consolidate_bibs(data, mode="replace") == 1
    assert data["bib"][0]["volume"] == "13"
    assert _taken(data) == {1: ["volume"]}


def test_replace_blocks_scoreless_doi_title_laundering_across_passes():
    """A scoreless same-DOI match that filled a missing title/author on pass 1
    must not treat those consolidated fields as printed corroboration on pass 2."""
    data = _data(
        bib=[
            {
                "bib_id": 1,
                "doi": "10.1000/bare-launder",
                "title": None,
                "authors": None,
                "volume": "12",
                "year": 2020,
            }
        ],
        bib_match=[
            {
                "bib_id": 1,
                "service": "crossref",
                "score": None,
                "doi": "10.1000/bare-launder",
                "title": "Unverified Registry Title",
                "author": [{"given": "Alex", "family": "Taylor"}],
                "volume": "99",
                "year": 2024,
            }
        ],
    )
    # Pass 1 fills the missing title but preserves printed volume & year.
    assert consolidate_bibs(data, mode="fill") == 1
    assert data["bib"][0]["title"] == "Unverified Registry Title"
    assert data["bib"][0]["volume"] == "12"
    assert data["bib"][0]["year"] == 2020

    # Pass 2 (mode="replace") sees the filled title in the consolidation receipt
    # and must still block destructive overwrite of printed volume & year.
    assert consolidate_bibs(data, mode="replace") == 0
    assert data["bib"][0]["volume"] == "12"
    assert data["bib"][0]["year"] == 2020
    assert _taken(data) == {1: ["title"]}

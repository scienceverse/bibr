from bibr.enrich.references import (
    _best_title_candidate,
    _families_overlap,
    _TitleCandidate,
)
from bibr.enrich.schemas import CrossrefAuthor, CrossrefWorkItem


def _cand(
    title: str,
    *,
    year: int | None = None,
    families: list[str] | None = None,
) -> _TitleCandidate:
    return _TitleCandidate(
        title=title,
        year=year,
        work_type=None,
        doi=None,
        authors=tuple(CrossrefAuthor(given="", family=f) for f in (families or ())),
        container=None,
        volume=None,
        first_page=None,
    )


def test_families_overlap_true():
    assert _families_overlap("Smith, J. and Doe, A.", ["Smith"]) is True


def test_families_overlap_false():
    assert _families_overlap("Smith, J.", ["Nobody"]) is False


def test_families_overlap_skips_short_family():
    assert _families_overlap("S and others", ["S"]) is False  # len < 2 skipped


def test_score_exact_title_no_penalty():
    assert _best_title_candidate("Deep Learning", [_cand("Deep Learning")]) == (0, 100.0)


def test_score_year_penalty_rejects_below_threshold():
    # Exact title (100) with >2-year mismatch -> x0.5 = 50 (< 80 threshold -> rejected)
    assert (
        _best_title_candidate(
            "Deep Learning",
            [_cand("Deep Learning", year=2020)],
            ref_year=2010,
        )
        is None
    )


def test_score_year_within_two_no_penalty():
    assert _best_title_candidate(
        "Deep Learning",
        [_cand("Deep Learning", year=2020)],
        ref_year=2019,
    ) == (0, 100.0)


def test_score_author_penalty_rejects_when_no_overlap():
    # Exact title (100), ref_authors present, no family overlap -> x0.7 = 70 (< 80 -> rejected)
    assert (
        _best_title_candidate(
            "Deep Learning",
            [_cand("Deep Learning", families=["Jones"])],
            ref_authors="Smith",
        )
        is None
    )


def test_score_author_no_penalty_with_overlap():
    assert _best_title_candidate(
        "Deep Learning",
        [_cand("Deep Learning", families=["Smith"])],
        ref_authors="Smith",
    ) == (0, 100.0)


def test_crossref_and_resolver_inputs_score_identically():
    """Regression guard: equivalent records in CrossRef-raw vs resolver-Candidate
    shape reduce to the same candidate, so the one scorer sees one record."""
    ref_title, ref_year, ref_authors = "Attention Is All You Need", 2017, "Vaswani"
    cr_item = {
        "DOI": "10.1000/attention",
        "title": ["Attention Is <i>All</i> You Need"],
        "issued": {"date-parts": [[2017]]},
        "author": [{"family": "Vaswani", "given": "Ashish"}],
        "container-title": ["Advances in Neural Information Processing Systems"],
        "volume": "30",
        "page": "5998-6008",
        "type": "proceedings-article",
    }
    resolver_cand = {
        "doi": "10.1000/attention",
        "title": "Attention Is <i>All</i> You Need",
        "year": 2017,
        "authors": [{"family": "Vaswani", "given": "Ashish"}],
        "container": "Advances in Neural Information Processing Systems",
        "volume": "30",
        "first_page": "5998",
        "type": "proceedings-article",
    }
    from_crossref = _TitleCandidate.from_crossref(CrossrefWorkItem.from_raw(cr_item))
    from_resolver = _TitleCandidate.from_resolver(resolver_cand)
    assert from_crossref == from_resolver
    assert from_crossref.title == "Attention Is All You Need"
    assert _best_title_candidate(
        ref_title,
        [from_crossref],
        ref_year=ref_year,
        ref_authors=ref_authors,
    ) == (0, 100.0)

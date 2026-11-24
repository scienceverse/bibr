from unittest.mock import Mock

import pytest

from bibr.clients import ref_llm
from bibr.config import GlobalSettings
from bibr.export.models import ReferenceReviewExport
from bibr.extract import ref_extractor as ref_extractor_mod
from bibr.extract.ref_extractor import ReferenceExtractor, _finalize_reference_fields
from bibr.extract.ref_review import coverage, fold, improves, reasons
from bibr.models import PaperReference
from bibr.paper_contents import PaperContents


def reference(title, **kwargs):
    return PaperReference(
        bib_id=1,
        title=title,
        authors=None,
        year=None,
        container=None,
        first_page=None,
        volume=None,
        **kwargs,
    )


def test_plausible_but_incomplete_ner_parse_is_flagged():
    text = "Smith J. 2020. A long source title. Journal of Tests."
    parsed = reference("A long source title")
    flags = reasons(text, parsed, min_coverage=0.8, long_chars=1200)
    assert "missing_printed_year" in flags and "unassigned_words" in flags
    assert coverage(text, parsed) < 0.8


def test_complete_parse_stays_on_fast_path():
    parsed = PaperReference(
        bib_id=1,
        title="A test",
        authors="Smith J",
        year=2020,
        container="Journal",
        first_page=None,
        volume=None,
    )
    assert (
        reasons("Smith J. 2020. A test. Journal.", parsed, min_coverage=0.8, long_chars=1200) == ()
    )


def test_supported_primary_fields_cannot_disappear_during_review():
    current = PaperReference(
        bib_id=1,
        title="Work",
        authors="Smith J",
        year=2020,
        container=None,
        first_page=None,
        volume=None,
    )
    candidate = reference("Work")
    assert not improves(
        "Smith J. 2020. Work.", current, candidate, min_coverage=0.8, long_chars=1200
    )


def test_printed_suffix_restored_only_when_unambiguous():
    assert (
        _finalize_reference_fields({"title": "Work", "year": 2005}, "Smith (2005a). Work.")[
            "year_suffix"
        ]
        == "a"
    )
    assert "year_suffix" not in _finalize_reference_fields(
        {"title": "Work", "year": 2005}, "2005a and 2005b. Work."
    )
    assert "year_suffix" not in _finalize_reference_fields(
        {"title": "Work", "year": 2005}, "2005abc. Work."
    )


async def test_cascade_is_aligned_bounded_and_retains_failed_ner(monkeypatch):
    config = GlobalSettings(
        REF_LLM_BASE_URL="http://reference.test/v1",
        REF_LLM_MODEL="trained-ref",
        REF_NER_LLM_MAX_REVIEWS=2,
    )
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    extractor = ReferenceExtractor(contents, settings=config, llm_client=Mock())
    original = [None, reference("Second"), reference("Third")]
    monkeypatch.setattr(extractor, "_parse_references_ner_aligned", Mock(return_value=original))
    calls = []

    async def parse_batch(strings, settings, **kwargs):
        calls.append(strings)
        return [dict.fromkeys(ref_llm.FIELDS) | {"title": "First"}, None]

    monkeypatch.setattr(ref_llm, "parse_batch", parse_batch)
    result = await extractor._parse_references_ner_review_aligned(
        [
            "First",
            "Second work 2020",
            "Third work 2021",
        ]
    )
    assert calls == [["First", "Second work 2020"]]
    assert result[0].title == "First"
    assert result[1] is original[1] and result[2] is original[2]
    receipt = ReferenceReviewExport.model_validate(contents.reference_review_receipt)
    assert (
        receipt.flagged,
        receipt.attempted,
        receipt.accepted,
        receipt.failed,
        receipt.skipped,
    ) == (3, 2, 1, 1, 1)


async def test_weaker_review_is_rejected(monkeypatch):
    config = GlobalSettings(
        REF_LLM_BASE_URL="http://reference.test/v1", REF_LLM_MODEL="trained-ref"
    )
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    extractor = ReferenceExtractor(contents, settings=config, llm_client=Mock())
    original = reference("Supported work")
    monkeypatch.setattr(extractor, "_parse_references_ner_aligned", Mock(return_value=[original]))

    async def parse_batch(strings, settings, **kwargs):
        return [dict.fromkeys(ref_llm.FIELDS) | {"title": "work"}]

    monkeypatch.setattr(ref_llm, "parse_batch", parse_batch)
    result = await extractor._parse_references_ner_review_aligned(
        ["Smith J. 2020. Supported work."]
    )
    assert result == [original]
    assert contents.reference_review_receipt["rejected"] == 1


async def test_unconfigured_and_disabled_review_never_calls_server(monkeypatch):
    for enabled in [True, False]:
        config = GlobalSettings(REF_NER_LLM_FALLBACK=enabled)
        contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
        extractor = ReferenceExtractor(contents, settings=config, llm_client=Mock())
        original = reference("Work")
        monkeypatch.setattr(
            extractor, "_parse_references_ner_aligned", Mock(return_value=[original])
        )
        monkeypatch.setattr(
            ref_llm, "parse_batch", Mock(side_effect=AssertionError("unexpected request"))
        )
        assert await extractor._parse_references_ner_review_aligned(["Work 2020"]) == [original]
        if enabled:
            assert contents.reference_review_receipt["status"] == "not_configured"


def test_review_counts_are_verified_by_export_model():
    with pytest.raises(ValueError, match="review attempts"):
        ReferenceReviewExport(
            model="trained",
            status="configured",
            flagged=2,
            attempted=2,
            accepted=1,
            failed=0,
            rejected=0,
            skipped=0,
            reasons={},
        )


def test_fold_applies_nfkc_normalization():
    assert fold("ＡＢＣ\u3000ﬁnding\u2013test") == "abc finding-test"


def test_cjk_tokenization_splits_ideographs_and_kana():
    text = "田中太郎. 2020. 深層学習の研究. 情報処理学会誌."
    partial = PaperReference(
        bib_id=1,
        title="深層学習の研究",
        authors="田中太郎",
        year=2020,
        container=None,
        first_page=None,
        volume=None,
    )
    full = PaperReference(
        bib_id=1,
        title="深層学習の研究",
        authors="田中太郎",
        year=2020,
        container="情報処理学会誌",
        first_page=None,
        volume=None,
    )
    cov_partial = coverage(text, partial)
    assert 0.5 < cov_partial < 0.8
    assert coverage(text, full) == pytest.approx(1.0)
    assert reasons(text, full, min_coverage=0.8, long_chars=1200) == ()

    mixed = "Smith J. 2020. COVID研究."
    mixed_partial = PaperReference(
        bib_id=1,
        title="COVID",
        authors="Smith J",
        year=2020,
        container=None,
        first_page=None,
        volume=None,
    )
    assert 0.4 < coverage(mixed, mixed_partial) < 0.8


def test_coverage_strips_urls_dois_and_citation_boilerplate():
    web_ref = (
        "Smith J, Doe A, et al. 2020. Deep learning guide. Example Press, "
        "vol. 4, no. 2, pp. 10-20. Retrieved from https://example.org/paper.pdf"
    )
    web_parsed = PaperReference(
        bib_id=1,
        title="Deep learning guide",
        authors="Smith J, Doe A",
        year=2020,
        container="Example Press",
        volume="4",
        issue="2",
        first_page="10",
        last_page="20",
        url="https://example.org/paper.pdf",
    )
    assert coverage(web_ref, web_parsed) == pytest.approx(1.0)
    assert reasons(web_ref, web_parsed, min_coverage=0.8, long_chars=1200) == ()

    doi_ref = (
        "Doe A. 2021. Paper title. Journal of Science, eds. Brown B, "
        "pp. 1-9. doi:10.1038/s41586-020-2649-2 Available from www.nature.com/articles/s41586"
    )
    doi_parsed = PaperReference(
        bib_id=1,
        title="Paper title",
        authors="Doe A",
        year=2021,
        container="Journal of Science",
        editors="Brown B",
        volume=None,
        first_page="1",
        last_page="9",
        doi="10.1038/s41586-020-2649-2",
    )
    assert coverage(doi_ref, doi_parsed) == pytest.approx(1.0)
    assert reasons(doi_ref, doi_parsed, min_coverage=0.8, long_chars=1200) == ()


def test_unsupported_uses_ordered_token_containment_and_dehyphenation():
    ref_dehyph = "Smith J. 2020. Multi-\nlevel modeling in practice. Journal."
    parsed_dehyph = PaperReference(
        bib_id=1,
        title="Multilevel modeling in practice",
        authors="Smith J",
        year=2020,
        container="Journal",
        first_page=None,
        volume=None,
    )
    assert "unsupported_title" not in reasons(
        ref_dehyph, parsed_dehyph, min_coverage=0.8, long_chars=1200
    )

    ref_delim = "Smith, J.; Doe, A. (2020). Study: Part 1. Journal."
    parsed_delim = PaperReference(
        bib_id=1,
        title="Study - Part 1",
        authors="Smith J, Doe A",
        year=2020,
        container="Journal",
        first_page=None,
        volume=None,
    )
    flags_delim = reasons(ref_delim, parsed_delim, min_coverage=0.8, long_chars=1200)
    assert "unsupported_title" not in flags_delim
    assert "unsupported_authors" not in flags_delim

    hallucinated = PaperReference(
        bib_id=1,
        title="Invented title",
        authors="Smith J",
        year=2020,
        container="Journal",
        first_page=None,
        volume=None,
    )
    assert "unsupported_title" in reasons(
        ref_delim, hallucinated, min_coverage=0.8, long_chars=1200
    )

    wrong_number = PaperReference(
        bib_id=1,
        title="Study - Part 2",
        authors="Smith J, Doe A",
        year=2020,
        container="Journal",
        first_page=None,
        volume=None,
    )
    assert "unsupported_title" in reasons(
        ref_delim, wrong_number, min_coverage=0.8, long_chars=1200
    )

    reordered = PaperReference(
        bib_id=1,
        title="Part 1 Study",
        authors="Smith J, Doe A",
        year=2020,
        container="Journal",
        first_page=None,
        volume=None,
    )
    assert "unsupported_title" in reasons(ref_delim, reordered, min_coverage=0.8, long_chars=1200)


def test_improves_accepts_cleaner_stripped_parse_and_rejects_truncation():
    ref = "Smith J. 2020. Deep learning. Workshop Proceedings, New York."
    # NER shoved location into title and missed the year -> old coverage is 1.0.
    noisy_ner = PaperReference(
        bib_id=1,
        title="Deep learning. Workshop Proceedings, New York",
        authors="Smith J",
        year=None,
        container=None,
        first_page=None,
        volume=None,
    )
    # Reviewer cleanly splits title/container/year and drops location -> lower coverage (~0.71).
    clean_review = PaperReference(
        bib_id=1,
        title="Deep learning",
        authors="Smith J",
        year=2020,
        container="Workshop Proceedings",
        first_page=None,
        volume=None,
    )
    assert coverage(ref, clean_review) < coverage(ref, noisy_ner)
    assert improves(ref, noisy_ner, clean_review, min_coverage=0.7, long_chars=1200)

    # Low CRF marginal alone must NOT allow a truncated title regression.
    supported = reference("Supported work")
    truncated_title = reference("work")
    assert not improves(
        "Smith J. 2020. Supported work.",
        supported,
        truncated_title,
        min_coverage=0.8,
        long_chars=1200,
        min_marginal=0.2,
    )
    assert not improves(
        "Smith J. 2020. Supported work.",
        supported,
        truncated_title,
        min_coverage=0.2,
        long_chars=1200,
        min_marginal=0.2,
    )


def test_reasons_emits_truncated_input_and_low_crf_confidence():
    parsed = PaperReference(
        bib_id=1,
        title="A test",
        authors="Smith J",
        year=2020,
        container="Journal",
        first_page=None,
        volume=None,
    )
    flags = reasons(
        "Smith J. 2020. A test. Journal.",
        parsed,
        min_coverage=0.8,
        long_chars=1200,
        truncated=True,
        min_marginal=0.25,
        low_confidence_threshold=0.5,
    )
    assert flags == ("truncated_input", "low_crf_confidence")
    assert (
        reasons(
            "Smith J. 2020. A test. Journal.",
            parsed,
            min_coverage=0.8,
            long_chars=1200,
            truncated=False,
            min_marginal=0.8,
            low_confidence_threshold=0.5,
        )
        == ()
    )


async def test_ref_extractor_plumbs_ner_diagnostics_and_clears_stale_state(monkeypatch):
    class _FakeOnnxLikeParser:
        session = None
        last_truncated_count = 1
        last_diagnostics = [
            {"truncated": True, "min_marginal": 0.2, "mean_marginal": 0.6},
        ]

        def parse_batch(self, texts, batch_size=32):
            return [
                {"authors": "Smith J", "title": "A test", "year": 2020, "container": "Journal"}
                for _ in texts
            ]

    config = GlobalSettings(
        REF_LLM_BASE_URL="http://reference.test/v1",
        REF_LLM_MODEL="trained-ref",
    )
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    extractor = ReferenceExtractor(contents, settings=config, llm_client=Mock())
    monkeypatch.setattr(
        ref_extractor_mod, "_get_ner_parser", lambda *_a, **_kw: _FakeOnnxLikeParser()
    )

    async def parse_batch(strings, settings, **kwargs):
        return [
            dict.fromkeys(ref_llm.FIELDS)
            | {"authors": "Smith J", "title": "A test", "year": 2020, "container": "Journal"}
            for _ in strings
        ]

    monkeypatch.setattr(ref_llm, "parse_batch", parse_batch)
    await extractor._parse_references_ner_review_aligned(["Smith J. 2020. A test. Journal."])
    receipt = ReferenceReviewExport.model_validate(contents.reference_review_receipt)
    assert receipt.flagged == 1
    assert receipt.accepted == 1
    assert receipt.reasons == {"truncated_input": 1, "low_crf_confidence": 1}

    # Now mock _parse_references_ner_aligned without diagnostics; stale state must be cleared.
    contents2 = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    extractor.contents = contents2
    clean_parsed = PaperReference(
        bib_id=1,
        title="A test",
        authors="Smith J",
        year=2020,
        container="Journal",
        first_page=None,
        volume=None,
    )
    monkeypatch.setattr(
        extractor, "_parse_references_ner_aligned", Mock(return_value=[clean_parsed])
    )
    monkeypatch.setattr(
        ref_llm, "parse_batch", Mock(side_effect=AssertionError("unexpected request"))
    )
    await extractor._parse_references_ner_review_aligned(["Smith J. 2020. A test. Journal."])
    receipt2 = ReferenceReviewExport.model_validate(contents2.reference_review_receipt)
    assert receipt2.flagged == 0
    assert receipt2.reasons == {}


def test_fold_and_reasons_handle_unicode_and_soft_hyphen_dehyphenation():
    assert fold("multi\u2010level\u2011test") == "multi-level-test"
    assert fold("Electro\u00adchemical") == "electrochemical"
    assert fold("Electro\u00ad\nchemical") == "electrochemical"

    for sep in ("\u2010\n", "\u2011\n", "\u00ad\n", "\u00ad"):
        ref = f"Smith J. 2020. Electro{sep}chemical synthesis. J Chem."
        parsed = PaperReference(
            bib_id=1,
            title="Electrochemical synthesis",
            authors="Smith J",
            year=2020,
            container="J Chem",
            first_page=None,
            volume=None,
        )
        flags = reasons(ref, parsed, min_coverage=0.8, long_chars=1200)
        assert "unsupported_title" not in flags
        if sep.startswith("\u00ad"):
            assert flags == ()


def test_improves_accepts_truncated_secondary_recovery_with_high_marginal():
    ref = (
        "Smith J. 2020. A long biomedical study title. Journal of Testing, "
        "12(3), 10-20. https://doi.org/10.1000/xyz123"
    )
    current = PaperReference(
        bib_id=1,
        title="A long biomedical study title",
        authors="Smith J",
        year=2020,
        container="Journal of Testing",
        first_page=None,
        volume=None,
    )
    recovered = PaperReference(
        bib_id=1,
        title="A long biomedical study title",
        authors="Smith J",
        year=2020,
        container="Journal of Testing",
        volume="12",
        issue="3",
        first_page="10",
        last_page="20",
        doi="10.1000/xyz123",
        url="https://doi.org/10.1000/xyz123",
    )
    assert reasons(
        ref, current, min_coverage=0.8, long_chars=1200, truncated=True, min_marginal=0.9
    ) == ("truncated_input",)
    assert improves(
        ref, current, recovered, min_coverage=0.8, long_chars=1200, truncated=True, min_marginal=0.9
    )
    # No secondary field added and no error cleared -> must not replace.
    assert not improves(
        ref, current, current, min_coverage=0.8, long_chars=1200, truncated=True, min_marginal=0.9
    )
    # Not truncated and no flags -> adding secondary field alone does not trigger replacement.
    assert not improves(
        ref,
        current,
        recovered,
        min_coverage=0.8,
        long_chars=1200,
        truncated=False,
        min_marginal=0.9,
    )
    # Truncated recovery must still reject weakening authors even when DOI is added.
    weakened_authors = recovered.model_copy(update={"authors": "Smith"})
    assert not improves(
        ref,
        current,
        weakened_authors,
        min_coverage=0.8,
        long_chars=1200,
        truncated=True,
        min_marginal=0.9,
    )


async def test_ref_extractor_accepts_truncated_high_marginal_trailing_recovery(monkeypatch):
    class _TruncatedHighConfParser:
        session = None
        last_truncated_count = 1
        last_diagnostics = [
            {"truncated": True, "min_marginal": 0.9, "mean_marginal": 0.95},
        ]

        def parse_batch(self, texts, batch_size=32):
            return [
                {
                    "authors": "Smith J",
                    "title": "A test",
                    "year": 2020,
                    "container": "Journal",
                }
                for _ in texts
            ]

    config = GlobalSettings(
        REF_LLM_BASE_URL="http://reference.test/v1",
        REF_LLM_MODEL="trained-ref",
    )
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    extractor = ReferenceExtractor(contents, settings=config, llm_client=Mock())
    monkeypatch.setattr(
        ref_extractor_mod, "_get_ner_parser", lambda *_a, **_kw: _TruncatedHighConfParser()
    )

    async def parse_batch(strings, settings, **kwargs):
        return [
            dict.fromkeys(ref_llm.FIELDS)
            | {
                "authors": "Smith J",
                "title": "A test",
                "year": 2020,
                "container": "Journal",
                "volume": "12",
                "first_page": "10",
                "last_page": "20",
                "doi": "10.1000/xyz",
            }
            for _ in strings
        ]

    monkeypatch.setattr(ref_llm, "parse_batch", parse_batch)
    refs = await extractor._parse_references_ner_review_aligned(
        ["Smith J. 2020. A test. Journal 12:10-20. doi:10.1000/xyz"]
    )
    receipt = ReferenceReviewExport.model_validate(contents.reference_review_receipt)
    assert (receipt.flagged, receipt.accepted, receipt.rejected) == (1, 1, 0)
    assert receipt.reasons == {"truncated_input": 1}
    assert refs[0].doi == "10.1000/xyz"
    assert refs[0].volume == "12"
    assert (refs[0].first_page, refs[0].last_page) == ("10", "20")


def test_improves_rejects_primary_shrinking_with_secondary_and_allows_container_cleanup():
    ref = "Smith J. 2020. Supported work. Nature 5."
    cur = PaperReference(
        bib_id=1,
        title="Supported work",
        authors="Smith J",
        year=2020,
        container="Nature",
        first_page=None,
        volume=None,
    )
    shrunk_with_volume = PaperReference(
        bib_id=1,
        title="work",
        authors="Smith J",
        year=2020,
        container="Nature",
        first_page=None,
        volume="5",
    )
    assert not improves(
        ref, cur, shrunk_with_volume, min_coverage=0.7, long_chars=1200, min_marginal=0.2
    )
    assert not improves(
        ref,
        cur,
        shrunk_with_volume,
        min_coverage=0.7,
        long_chars=1200,
        truncated=True,
        min_marginal=0.9,
    )

    ref_authors = "Smith J, Doe A. 2020. Supported work. Nature 5."
    cur_authors = PaperReference(
        bib_id=1,
        title="Supported work",
        authors="Smith J, Doe A",
        year=2020,
        container="Nature",
        first_page=None,
        volume=None,
    )
    shrunk_authors = cur_authors.model_copy(update={"authors": "Smith J", "volume": "5"})
    assert not improves(
        ref_authors,
        cur_authors,
        shrunk_authors,
        min_coverage=0.7,
        long_chars=1200,
        min_marginal=0.2,
    )

    # Legitimate trailing non-bibliographic junk cleanup in container/publisher under low_crf_confidence.
    ref_clean = "Smith J. 2020. Deep learning. Workshop Proceedings, New York."
    noisy_container = PaperReference(
        bib_id=1,
        title="Deep learning",
        authors="Smith J",
        year=2020,
        container="Workshop Proceedings, New York",
        first_page=None,
        volume=None,
    )
    clean_container = noisy_container.model_copy(update={"container": "Workshop Proceedings"})
    assert improves(
        ref_clean,
        noisy_container,
        clean_container,
        min_coverage=0.7,
        long_chars=1200,
        min_marginal=0.2,
    )

    ref_pub = "Smith J. 2020. Deep learning. Academic Press, London."
    noisy_pub = PaperReference(
        bib_id=1,
        title="Deep learning",
        authors="Smith J",
        year=2020,
        container=None,
        publisher="Academic Press, London",
        first_page=None,
        volume=None,
    )
    clean_pub = noisy_pub.model_copy(update={"publisher": "Academic Press"})
    assert improves(
        ref_pub, noisy_pub, clean_pub, min_coverage=0.7, long_chars=1200, min_marginal=0.2
    )

    # Dropping container completely or truncating leading word must stay rejected.
    dropped_container = noisy_container.model_copy(update={"container": None})
    assert not improves(
        ref_clean,
        noisy_container,
        dropped_container,
        min_coverage=0.3,
        long_chars=1200,
        min_marginal=0.2,
    )
    truncated_leading_container = noisy_container.model_copy(update={"container": "Proceedings"})
    assert not improves(
        ref_clean,
        noisy_container,
        truncated_leading_container,
        min_coverage=0.3,
        long_chars=1200,
        min_marginal=0.2,
    )

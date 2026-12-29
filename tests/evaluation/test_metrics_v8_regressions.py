"""Regression tests for every metrics_version=8 scorer and evaluator fix."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from evaluation.evaluate import (
    _evaluate_extracted,
    _normalize_orcid,
    affiliation_exact_rate,
    affiliation_sim,
    append_missing_papers,
    check_quality_gate,
    corresponding_acc,
    email_attributed_f1,
    evaluate_sections,
    orcid_attributed_f1,
    save_results,
    save_section_results,
)
from evaluation.validation_metrics import (
    _pages_correct,
    _ref_similarity,
    abstract_ned,
    abstract_rouge_l,
    authors_fullname_f1,
    match_references,
    normalize_doi,
    ref_field_scores,
    title_exact_norm,
    title_similarity,
    title_soft_match,
)


class TestAffiliationSimV8:
    def test_case_insensitive_and_diacritic_normalized(self):
        e = [{"given": "Ada", "family": "Lovelace", "affiliation": "MIT"}]
        g = [{"given": "Ada", "family": "Lovelace", "affiliation": "mit"}]
        assert affiliation_sim(e, g) == 1.0
        assert affiliation_exact_rate(e, g) == 1.0

        e2 = [{"given": "Marie", "family": "Curie", "affiliation": "UNIVERSITÉ DE PARIS"}]
        g2 = [{"given": "Marie", "family": "Curie", "affiliation": "Universite de Paris"}]
        assert affiliation_sim(e2, g2) == 1.0

    def test_blocks_single_token_subset_exploit(self):
        e = [{"given": "Ada", "family": "Lovelace", "affiliation": "of"}]
        g = [
            {
                "given": "Ada",
                "family": "Lovelace",
                "affiliation": "Department of Biology, Stanford University, CA",
            }
        ]
        assert affiliation_sim(e, g) < 0.25

    def test_pairs_same_family_authors_by_given_name_first(self):
        # Reversed extraction order with same surname but distinct given names
        e = [
            {"given": "Bob", "family": "Smith", "affiliation": "Harvard University"},
            {"given": "Alice", "family": "Smith", "affiliation": "Oxford University"},
        ]
        g = [
            {"given": "Alice", "family": "Smith", "affiliation": "Oxford University"},
            {"given": "Bob", "family": "Smith", "affiliation": "Harvard University"},
        ]
        assert affiliation_sim(e, g) == 1.0
        assert affiliation_exact_rate(e, g) == 1.0


class TestTitleAndAbstractNormalizationV8:
    def test_title_soft_handles_combining_diacritics_and_ligatures(self):
        assert title_soft_match("Café", "Cafe\u0301") == 1.0
        assert title_soft_match("The ﬁnal analysis", "The final analysis") == 1.0
        assert title_exact_norm("The ﬁnal analysis!", "the final analysis") == 1.0
        assert title_exact_norm("The final", "The final analysis of data") == 0.0

    def test_title_similarity_is_case_insensitive(self):
        assert title_similarity("HELLO WORLD", "hello world") == 1.0

    def test_abstract_rouge_l_handles_cjk_and_punctuation(self):
        # Single trailing punctuation change in CJK previously scored 0.0 under .split()
        score = abstract_rouge_l(
            "本研究探讨深度学习方法在医学中的应用。", "本研究探讨深度学习方法在医学中的应用"
        )
        assert score == 1.0
        assert abstract_ned("ﬁnal test", "FINAL TEST") == 1.0


class TestAuthorsFullnameTokenGuardV8:
    @pytest.mark.parametrize(
        ("ext", "gold"),
        [
            ([{"given": "John", "family": "S"}], [{"given": "John", "family": "Smith"}]),
            ([{"given": "Kaisin", "family": "X"}], [{"given": "Kaisin", "family": "Yee"}]),
            ([{"given": "Rob", "family": "Smith"}], [{"given": "Robertson", "family": "Smith"}]),
            (
                [{"given": "John", "family": "Smith University"}],
                [{"given": "John", "family": "Smith"}],
            ),
        ],
    )
    def test_truncated_wrong_or_glued_names_fail(self, ext, gold):
        assert authors_fullname_f1(ext, gold) == 0.0

    def test_legitimate_initials_and_middle_names_pass(self):
        assert (
            authors_fullname_f1(
                [{"given": "J.", "family": "Smith"}], [{"given": "John", "family": "Smith"}]
            )
            == 1.0
        )
        assert (
            authors_fullname_f1(
                [{"given": "John Andrew", "family": "Smith"}],
                [{"given": "John", "family": "Smith"}],
            )
            == 1.0
        )


class TestReferenceMetricsV8:
    def test_level5_year_and_title_require_whole_tokens(self):
        # "2020" must not match "20201" and short stopwords must not match substrings
        gold = {"unstructured": "Smith (20201). Some totally unrelated text about frogs and lakes."}
        ext = {"authors": "Smith", "year": "2020", "title": "A study of a thing in an area"}
        assert _ref_similarity(ext, gold) == 0.0

    def test_tiebreak_is_order_independent(self):
        gold = [
            {"authors_list": ["Smith"], "year": "2020", "container": "Nature"},
            {"authors_list": ["Smith"], "year": "2020", "container": "Science"},
        ]
        ext = [
            {"authors": "J. Smith", "year": "2020", "container": "Science"},
            {"authors": "J. Smith", "year": "2020", "container": "Nature"},
        ]
        # Even though both pairs tie at tier 0.7 (author+year), container breaks the tie!
        assert set(match_references(ext, gold).pairs) == {(0, 1), (1, 0)}

    def test_ref_author_precision_guard_and_volume_and_abbreviated_pages(self):
        gold = [
            {
                "title": "Example Paper",
                "authors_list": ["Smith"],
                "volume": "E123",
                "first_page": "1234",
                "last_page": "1240",
                "doi": "10.1000/abc",
            }
        ]
        # 10 hallucinated authors alongside Smith should fail ref_author_acc and drop ref_author_f1
        ext_halluc = [
            {
                "title": "Example Paper",
                "authors_list": ["Smith", "Fake1", "Fake2", "Fake3", "Fake4", "Fake5"],
                "volume": "e123",
                "first_page": "1234",
                "last_page": "40",
                "doi": "10.1000/abc",
            }
        ]
        scores = ref_field_scores(ext_halluc, gold)
        assert scores["ref_author_recall"] == 1.0
        assert scores["ref_author_acc"] == 0.0
        assert scores["ref_author_f1"] < 0.4
        assert scores["ref_volume_acc"] == 1.0
        assert scores["ref_pages_acc"] == 1.0
        assert scores["ref_doi_precision"] == 1.0

    def test_pages_correct_handles_abbreviated_and_case(self):
        assert _pages_correct(
            {"first_page": "1234", "last_page": "40"},
            {"first_page": "1234", "last_page": "1240"},
        )
        assert _pages_correct(
            {"first_page": "s12", "last_page": "s18"},
            {"first_page": "S12", "last_page": "S18"},
        )


class TestNormalizeDoiAndIdentityV8:
    def test_normalize_doi_aligned_with_bibr_text(self):
        assert normalize_doi("urn:doi:10.1000/abc\u2013def?journalCode=xyz") == "10.1000/abc-def"
        assert (
            normalize_doi("10.1073/pnas.2501823122/-/DCSupplemental.") == "10.1073/pnas.2501823122"
        )
        assert normalize_doi("10.1000/foo(bar)") == "10.1000/foo(bar)"
        assert normalize_doi("10.1000/foo)") == "10.1000/foo"
        assert normalize_doi("not-a-doi") == ""

    def test_orcid_email_attribution_and_corresponding(self):
        assert (
            _normalize_orcid("https://www.orcid.org/0000-0002-1825-009x/") == "0000-0002-1825-009X"
        )
        assert _normalize_orcid("orcid:0000-0002-1825-009x") == "0000-0002-1825-009X"
        e = [
            {
                "family": "Müller ",
                "email": "b@x.org",
                "orcid": "0000-0002-1825-009x",
                "corresponding": True,
            },
            {"family": "Smith", "email": "a@x.org", "orcid": "", "corresponding": False},
        ]
        g = [
            {
                "family": "Muller",
                "email": "a@x.org",
                "orcid": "0000-0002-1825-009X",
                "corresponding": True,
            },
            {"family": "Smith", "email": "b@x.org", "orcid": "", "corresponding": False},
        ]
        # Swapped emails between authors: paper-level email_f1 would be 1.0, attributed catches it!
        assert email_attributed_f1(e, g) == 0.0
        assert orcid_attributed_f1(e, g) == 1.0
        assert corresponding_acc(e, g) == 1.0


class TestJoinOrderAndGatesV8:
    def test_hallucinated_doi_cannot_misjoin_onto_another_paper(self):
        gt_df = pd.DataFrame(
            [
                {
                    "doi": "10.1000/paper1",
                    "doi_printed": "10.1000/paper1",
                    "file_name": "p1.pdf",
                    "title": "Paper One",
                    "authors": [],
                    "keywords": [],
                    "abstract": "",
                    "reference_count": 0,
                    "references": [],
                },
                {
                    "doi": "10.1000/paper2",
                    "doi_printed": "10.1000/paper2",
                    "file_name": "p2.pdf",
                    "title": "Paper Two",
                    "authors": [],
                    "keywords": [],
                    "abstract": "",
                    "reference_count": 0,
                    "references": [],
                },
            ]
        )
        # p1 hallucinated p2's DOI! Filename-first join must keep p1 aligned to p1 (doi_match=0.0).
        extracted = [
            {
                "file_name": "p1.pdf",
                "doi": "10.1000/paper2",
                "title": "Paper One",
                "authors": [],
                "keywords": [],
                "abstract": "",
                "reference_count": 0,
                "references": [],
                "abstained": False,
            },
            {
                "file_name": "p2.pdf",
                "doi": "10.1000/paper2",
                "title": "Paper Two",
                "authors": [],
                "keywords": [],
                "abstract": "",
                "reference_count": 0,
                "references": [],
                "abstained": False,
            },
        ]
        report: dict = {}
        df = _evaluate_extracted(extracted, gt_df, report=report)
        assert len(df) == 2
        row_p1 = df[df["file_name"] == "p1.pdf"].iloc[0]
        row_p2 = df[df["file_name"] == "p2.pdf"].iloc[0]
        assert row_p1["doi_match"] == 0.0
        assert row_p1["title_soft"] == 1.0
        assert row_p2["doi_match"] == 1.0
        assert report["duplicate_gold_matches"] == []

    def test_threshold_gate_fails_on_nan_and_checks_penalized_mean(self):
        # All-NaN primary column must FAIL (never silently pass NaN < threshold == False)
        df_nan = pd.DataFrame(
            [
                {
                    "file_name": "p1.pdf",
                    "abstained": False,
                    "title_soft": 1.0,
                    "doi_match": None,
                    "abstract_rouge_l": 1.0,
                    "authors_fullname_f1": 1.0,
                    "ref_matching_f1": 1.0,
                    "ref_title_acc": 1.0,
                    "ref_year_acc": 1.0,
                    "ref_doi_recall": 1.0,
                }
            ]
        )
        failures = check_quality_gate(df_nan, threshold=0.8)
        assert any("doi_match" in f and "NaN" in f for f in failures)

        # Missing papers with empty base DataFrame must not crash
        only_missing = append_missing_papers(pd.DataFrame(), ["m1", "m2"])
        assert len(only_missing) == 2
        assert list(only_missing["missing"]) == [True, True]
        assert check_quality_gate(only_missing, min_pass_rate=0.5)

    def test_save_results_includes_provenance_ci95_and_simple_summary(self, tmp_path):
        pred_dir = tmp_path / "preds"
        gold_dir = tmp_path / "gold"
        pred_dir.mkdir()
        gold_dir.mkdir()
        for pid in ("p1", "p2"):
            (pred_dir / f"{pid}.json").write_text(
                json.dumps(
                    {
                        "schema_version": "12.6",
                        "extraction": {
                            "producer": {"name": "bibr", "version": "0.9.0", "commit": "abc123"},
                            "settings": {"mode": "standard", "ocr_backend": "text-layer"},
                        },
                        "validation": {"issues": [{"code": "VAL_TEST", "blocking": False}]},
                    }
                )
            )
            (gold_dir / f"{pid}.json").write_text(json.dumps({"paper_id": pid}))
        df = pd.DataFrame(
            [
                {
                    "doi": f"10.1/{pid}",
                    "file_name": f"{pid}.pdf",
                    "abstained": False,
                    "title_soft": 1.0,
                    "title_exact_norm": 1.0,
                    "doi_match": 1.0,
                    "authors_fullname_f1": 1.0,
                    "authors_exact_f1": 1.0,
                    "ref_matching_f1": 1.0,
                    "ref_count_exact": 1.0,
                }
                for pid in ("p1", "p2")
            ]
        )
        out = tmp_path / "eval.json"
        save_results(
            df,
            out,
            predictions_dir=pred_dir,
            gold_dirs=[gold_dir],
            expected_ids=["p1", "p2"],
        )
        payload = json.loads(out.read_text())
        assert payload["gold_tree_sha256"] and len(payload["gold_tree_sha256"]) == 64
        assert payload["expected_ids_sha256"] and len(payload["expected_ids_sha256"]) == 64
        assert payload["prediction_provenance"]["mixed_run"] is False
        assert payload["prediction_provenance"]["val_warning_rate"] == 1.0
        assert payload["simple_summary"]["papers_passed"] == {"k": 2, "n": 2, "rate": 1.0}
        assert payload["metrics"]["title_soft"]["ci_95"] is not None
        assert payload["pass_rate_ci_95"] is not None

    def test_sections_unsectioned_text_in_layout_recall_and_ids_scoped_coverage(self, tmp_path):
        pred_dir = tmp_path / "preds"
        sg_dir = tmp_path / "sg"
        pred_dir.mkdir()
        sg_dir.mkdir()
        (sg_dir / "p1.sectiongold.json").write_text(
            json.dumps(
                {
                    "paper_id": "p1",
                    "sections": {"intro": {"text": "alpha beta gamma delta", "pages": [1]}},
                    "unanchored": [],
                }
            )
        )
        (sg_dir / "p2.sectiongold.json").write_text(
            json.dumps(
                {
                    "paper_id": "p2",
                    "text_layer_usable": False,
                    "sections": {},
                    "unanchored": ["method"],
                }
            )
        )
        # Prediction emits text ONLY in an unsectioned row (section_id=None)
        (pred_dir / "p1.json").write_text(
            json.dumps(
                {
                    "section": [],
                    "text": [{"text_id": 1, "section_id": None, "text": "alpha beta gamma delta"}],
                }
            )
        )
        per_type, drop_rows, coverage = evaluate_sections(pred_dir, [sg_dir], ids={"p1"})
        assert coverage["papers_with_artifact"] == 1
        assert coverage["usable_text_layer"] == 1
        assert coverage["unanchored_sections"] == 0
        assert per_type["_total_body"]["layout_recall"]["mean"] == 1.0
        assert per_type["_total_body"]["micro_unigram_recall"] == 0.0

        sec_out = tmp_path / "sec.json"
        save_section_results(
            per_type,
            drop_rows,
            coverage,
            sec_out,
            predictions_dir=pred_dir,
            section_gold_dirs=[sg_dir],
            ids={"p1"},
        )
        sec_payload = json.loads(sec_out.read_text())
        assert sec_payload["section_gold_tree_sha256"] is not None
        assert sec_payload["generated_at"].endswith("Z")

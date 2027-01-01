"""Tests for bibr.structure.citation_matcher — reference-anchored Tier 2."""

import pytest

from bibr.models import PaperReference
from bibr.paper_contents import PaperSentence
from bibr.structure.citation_matcher import (
    _family_keys_for,
    detect_author_year_xrefs,
    extract_families,
    match_running_citations,
    match_with_candidates,
    resolve_citations_by_rules,
)


def _rule_xrefs(sents, refs):
    """Tier 2 as a run with no LLM reads it (``rules=True``)."""
    return detect_author_year_xrefs(sents, refs, rules=True)


def _ref(bib_id, authors, year=2020, year_suffix=None, is_in_press=False, title="", **printed):
    return PaperReference(
        bib_id=bib_id,
        title=title,
        authors=authors,
        year=year,
        year_suffix=year_suffix,
        is_in_press=is_in_press,
        **{"container": None, "first_page": None, "volume": None, **printed},
    )


def _sent(text_id, text):
    return PaperSentence(text_id=text_id, text=text, section_id=1, paragraph_id=1)


def test_family_first_citations_require_all_named_authors_in_order():
    refs = [
        _ref(1, "山田太郎,近藤茜"),
        _ref(2, "山田一郎 高橋健"),
        _ref(3, "鈴木京子", year=2019),
    ]
    text = "山田・高橋 (2020) と（山田，近藤 2020）を比較した（鈴木 2019）。"
    assert [x.xref_id for x in _rule_xrefs([_sent(1, text)], refs)] == [2, 1, 3]
    for bad in ("(山田 他 2020)", "(近藤,山田 2020)", "(山田,鈴木 2020)", "鈴木 (2018)"):
        assert not _rule_xrefs([_sent(2, bad)], refs)
    assert _rule_xrefs([_sent(1, "(山田 他 2020)")], refs[:1])[0].xref_id == 1
    assert _rule_xrefs([_sent(1, "(山田他 2020)")], refs[:1])[0].xref_id == 1


def test_sentence_connectives_are_outside_the_author_span():
    text = "Previously, Irving et al. (2020) reported the same pattern."
    (xref,) = _rule_xrefs([_sent(1, text)], [_ref(1, "Irving, B., Chen, A.")])
    assert xref.contents == "Irving et al. (2020)"
    (xref,) = _rule_xrefs(
        [_sent(1, "Kelly, Jones and Lin (2020) agree.")], [_ref(1, "Kelly, C., Jones, K., Lin, A.")]
    )
    assert xref.contents == "Kelly, Jones and Lin (2020)"


def test_lost_author_delimiters_need_et_al_and_a_unique_first_surname():
    from bibr.structure.citation_matcher import resolve_citations_by_rules

    refs = [_ref(1, "Anna J. Bell David Stone Rachel Smith")]
    cites = [(1, "(Bell et al., 2020)"), (2, "(Bell, 2020)"), (3, "(Stone et al., 2020)")]
    assert [x[2] for x in resolve_citations_by_rules(cites, refs)] == [(1,), (), ()]
    refs.append(_ref(2, "Lucas Bell Carla Chen Peter Pan"))
    assert not resolve_citations_by_rules(cites[:1], refs)[0][2]


def test_undated_whole_name_with_only_unrelated_undated_references():
    refs = [_ref(1, "Coastal Survey", 2021), _ref(2, "Northern Institute", None)]
    cites = [
        (1, "(Coastal Survey, n.d.)"),
        (2, "(Coastal Survey, 2021)"),
        (3, "(Northern Institute, n.d.)"),
    ]
    assert [r[2] for r in resolve_citations_by_rules(cites, refs)] == [(), (1,), (2,)]


class TestExtractFamilies:
    def test_apa_single(self):
        assert extract_families("Smith, J.") == ["Smith"]

    def test_apa_multi(self):
        assert extract_families("Smith, J. A., Jones, B. C., & Brown, D.") == [
            "Smith",
            "Jones",
            "Brown",
        ]

    def test_multi_word_family(self):
        assert extract_families("Della Sala, S.") == ["Della Sala"]

    def test_lowercase_particle(self):
        assert extract_families("van der Vyver, J. M.") == ["van der Vyver"]

    def test_continuation_dots(self):
        out = extract_families("Booij, L., Van der Does, W., . . Van der Kloot, W. A")
        assert "Booij" in out
        assert "Van der Kloot" in out

    def test_hyphenated(self):
        assert extract_families("Fei-Fei, L.") == ["Fei-Fei"]

    @pytest.mark.parametrize("rules", [False, True])
    @pytest.mark.parametrize(
        ("names", "families"),
        [
            ("Shyng, S. L.", ["Shyng"]),
            ("Fisher, J.J., Cole, C.", ["Fisher", "Cole"]),
            ("Fisher J, Cole C", ["Fisher", "Cole"]),
            ("Della Sala, S.", ["Della Sala"]),
        ],
    )
    def test_et_al_is_no_author(self, names, families, rules):
        for closing in (" et al.", ", et al.", " et al", ", & et. al."):
            assert extract_families(names + closing, rules=rules) == families

    @pytest.mark.parametrize("initials", ["J-K", "J.-K.", "J‐K", "J‑K"])
    def test_hyphenated_initials_keep_vancouver_and_apa_families(self, initials):
        assert extract_families(f"Li J, Su {initials}, Rowe-Hill PD") == [
            "Li",
            "Su",
            "Rowe-Hill",
        ]
        assert extract_families(f"Su, {initials}, & Rowe-Hill, P.") == ["Su", "Rowe-Hill"]

    def test_all_caps_surname_is_not_initials(self):
        assert extract_families("NGUYEN, T., & BERGSTROM, K.", rules=True) == [
            "NGUYEN",
            "BERGSTROM",
        ]
        assert extract_families("KOWALSKI T., LINDQVIST K.", rules=True) == [
            "KOWALSKI",
            "LINDQVIST",
        ]

    def test_all_caps_surname_is_initials_without_rules(self):
        assert extract_families("NGUYEN, T., & BERGSTROM, K.") == ["BERGSTROM"]

    @pytest.mark.parametrize(
        ("authors", "families"),
        [
            ("LEE, J., NGUYEN, T.", ["LEE", "NGUYEN"]),
            ("SÁ, J., SILVA, T.", ["SÁ", "SILVA"]),
            ("LI, J.", ["LI"]),
            ("MA, J. A., & LEE, K.", ["MA", "LEE"]),
            ("DE LA CRUZ, M., LEE, K.", ["DE LA CRUZ", "LEE"]),
        ],
    )
    def test_short_caps_surname_before_dotted_initials_is_a_surname(self, authors, families):
        assert extract_families(authors, rules=True) == families

    def test_short_caps_surname_is_initials_without_rules(self):
        assert extract_families("LEE, J., NGUYEN, T.") == []

    def test_short_caps_surname_does_not_link_its_coauthor_alone(self):
        refs = [_ref(1, "LEE, J., NGUYEN, T.", year=2016, title="A")]
        sents = [_sent(0, "As shown (Nguyen, 2016) here.")]
        assert _rule_xrefs(sents, refs) == []
        refs = [_ref(1, "SÁ, J., SILVA, T.", year=2016, title="A")]
        sents = [_sent(0, "As shown (Silva, 2016) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_first_author_of_a_short_caps_pair_is_the_one_cited_first(self):
        refs = [_ref(1, "LEE, J., NGUYEN, T.", year=2016, title="A")]
        sents = [_sent(0, "As shown (Lee & Nguyen, 2016) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_four_capital_initials_after_a_family_stay_initials(self):
        for rules in (False, True):
            assert extract_families("Li JAMK, Wu AB", rules=rules) == ["Li", "Wu"]
            assert extract_families("Smith JAMK, Jones AB", rules=rules) == ["Smith", "Jones"]

    def test_four_capital_initials_link_their_family(self):
        refs = [_ref(1, "Li JAMK, Wu AB", year=2016, title="A")]
        sents = [_sent(0, "As shown (Li & Wu, 2016) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    @pytest.mark.parametrize("name", ["MITRE ATLAS", "WORLD BANK", "CENTER TOSUCC"])
    def test_a_two_word_name_in_capitals_is_not_a_family_and_initials(self, name):
        assert extract_families(name, rules=True) == [name]
        assert extract_families(name) == [name]

    def test_a_two_word_capitalised_organisation_still_links(self):
        refs = [_ref(1, "MITRE ATLAS", year=2026, title="A")]
        sents = [_sent(0, "As shown (Mitre Atlas, 2026) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_a_capitals_family_keeps_short_initials(self):
        assert extract_families("NGUYEN TA, BERGSTROM K", rules=True) == ["NGUYEN", "BERGSTROM"]

    def test_short_caps_runs_stay_initials(self):
        for rules in (False, True):
            assert extract_families("Smith, JA, & Jones, K. B.", rules=rules) == ["Smith", "Jones"]
            assert extract_families("Smith, J. A. B. C.", rules=rules) == ["Smith"]
            assert extract_families("Lindqvist AJB, Okafor CD", rules=rules) == [
                "Lindqvist",
                "Okafor",
            ]


class TestFamilyKeys:
    def test_simple(self):
        assert _family_keys_for("Smith") == {"smith"}

    def test_possessive_stripped(self):
        assert _family_keys_for("Perruchet's") == {"perruchet"}

    def test_multi_word_indexes_last(self):
        assert _family_keys_for("van der Toorn") == {"van der toorn", "toorn"}

    def test_della_sala(self):
        assert _family_keys_for("Della Sala") == {"della sala", "sala"}

    def test_leading_marker_stripped_with_rules(self):
        assert _family_keys_for("*Lindqvist", rules=True) == {"lindqvist"}
        assert _family_keys_for("† Okafor", rules=True) == {"okafor"}
        assert _family_keys_for("(van der Toorn", rules=True) == {"van der toorn", "toorn"}

    def test_leading_marker_kept_without_rules(self):
        assert _family_keys_for("*Lindqvist") == {"*lindqvist"}


def test_reference_with_leading_marker_links():
    refs = [
        _ref(1, "*Lindqvist, K., & †Okafor, C.", year=2018),
        _ref(2, "Brandt, H.", year=2018),
    ]
    sents = [_sent(0, "This holds (Lindqvist & Okafor, 2018) and elsewhere (Brandt, 2018).")]
    assert sorted(x.xref_id for x in _rule_xrefs(sents, refs)) == [1, 2]
    # the exact reading cannot place the marked entry
    assert [x.xref_id for x in detect_author_year_xrefs(sents, refs)] == [2]


class TestRefIndexKeySets:
    def test_family_key_sets_precomputed(self):
        from bibr.structure.citation_matcher import _build_ref_index

        refs, _, _ = _build_ref_index([_ref(1, "Smith, J., & van der Toorn, J.", year=2020)])
        assert refs[0].family_key_sets == (
            frozenset(_family_keys_for("Smith")),
            frozenset(_family_keys_for("van der Toorn")),
        )


class TestThreePlusAuthorParen:
    """Current Tier 2 regex caps at 2 authors before '&'. New matcher handles N."""

    def test_three_authors(self):
        refs = [_ref(1, "Patton, G., Stanford, S., & Barratt, B.", year=1995)]
        sents = [
            _sent(0, "We used the Barratt Impulsiveness Scale (Patton, Stanford, & Barratt, 1995).")
        ]
        out = detect_author_year_xrefs(sents, refs)
        assert len(out) == 1
        assert out[0].xref_id == 1
        assert out[0].text_id == 0

    def test_five_authors(self):
        refs = [
            _ref(
                1,
                "Basso, A., Capitani, E., Della Sala, S., Laiacona, M., & Spinnler, H.",
                year=1987,
            )
        ]
        sents = [
            _sent(
                0,
                "Lesion studies (Basso, Capitani, Della Sala, Laiacona, & Spinnler, 1987) confirm.",
            )
        ]
        out = detect_author_year_xrefs(sents, refs)
        assert len(out) == 1 and out[0].xref_id == 1


class TestEtAlDisambiguation:
    """A bare 'et al.' must not manufacture certainty from list length."""

    def test_et_al_abstains_for_same_first_family_and_year(self):
        from bibr.structure import citation_matcher as cm

        refs = [
            PaperReference.model_validate(
                {
                    "bib_id": 23,
                    "title": "t",
                    # Non-APA: parsed as 3 families (Pollnac, Richard B., John J. Poggie)
                    "authors": "Pollnac, Richard B., and John J. Poggie",
                    "year": 2008,
                    "first_page": None,
                    "volume": None,
                    "container": None,
                }
            ),
            PaperReference.model_validate(
                {
                    "bib_id": 26,
                    "title": "t",
                    "authors": "Pollnac, Richard B., Susan Abbott-Jamieson, Courtland Smith, Marc L. Miller, Patricia M. Clay, and Bryan Oles",
                    "year": 2008,
                    "first_page": None,
                    "volume": None,
                    "container": None,
                }
            ),
        ]
        _r, by_year, ip = cm._build_ref_index(refs)
        cand = next(
            c for c in cm._find_candidates("As Pollnac et al. (2008) showed,", 1) if c.year == 2008
        )
        ref, tied = cm._match(cand, by_year, ip)
        assert ref is None
        assert set(tied) == {23, 26}


class TestSameFirstAuthorYearDisambiguation:
    """Two refs with same first author + year — must use 2nd author to pick."""

    def test_picks_correct_two_author_match(self):
        refs = [
            _ref(1, "Smith, J., & Jones, K.", year=2020),
            _ref(2, "Smith, J., & Williams, L.", year=2020),
        ]
        sents = [_sent(0, "As shown (Smith & Williams, 2020) this works.")]
        out = detect_author_year_xrefs(sents, refs)
        assert len(out) == 1
        assert out[0].xref_id == 2

    def test_ambiguous_returns_none(self):
        """When the cite has only the first author and 2 refs match equally,
        prefer no match (let Tier 3 disambiguate)."""
        refs = [
            _ref(1, "Smith, J., & Jones, K.", year=2020),
            _ref(2, "Smith, J., & Williams, L.", year=2020),
        ]
        sents = [_sent(0, "As shown (Smith, 2020) this works.")]
        out = detect_author_year_xrefs(sents, refs)
        assert out == []


class TestRulesAreOptIn:
    """Off, the matcher reads names exactly as it always did; ``rules`` adds readings."""

    TITLE = "Gradient methods for sparse signal recovery"

    @pytest.mark.parametrize(
        ("refs", "text", "with_rules"),
        [
            # a work listed twice
            (
                [
                    _ref(1, "Lindqvist, K.", title=TITLE),
                    _ref(2, "Lindqvist, K.", title=TITLE),
                ],
                "As shown (Lindqvist, 2020).",
                [1],
            ),
            # author count settles a tie
            (
                [
                    _ref(1, "Okafor, C., & Lund, K.", title="Two authors"),
                    _ref(2, "Okafor, C., Lund, K., & Brandt, H.", title="Three authors"),
                ],
                "As Okafor et al. (2020) showed, this holds.",
                [2],
            ),
            # a "Family Given" entry reached by its family
            (
                [_ref(1, "Okafor Chidi, Lund Karl, Brandt Hana", title="A")],
                "As shown (Okafor et al., 2020) here.",
                [1],
            ),
            # a misspelt family
            (
                [_ref(1, "Kowalczyk, A.", title="A"), _ref(2, "Brandt, H.", title="B")],
                "As shown (Kowalchyk, 2020) here.",
                [1],
            ),
            # a marker printed before the name
            (
                [_ref(1, "*Lindqvist, K.", title="A"), _ref(2, "Brandt, H.", title="B")],
                "As shown (Lindqvist, 2020) here.",
                [1],
            ),
            # a surname in capitals
            (
                [_ref(1, "NGUYEN, T.", title="A"), _ref(2, "Brandt, H.", title="B")],
                "As shown (Nguyen, 2020) here.",
                [1],
            ),
        ],
    )
    def test_readings_apply_only_with_rules(self, refs, text, with_rules):
        sents = [_sent(0, text)]

        assert detect_author_year_xrefs(sents, refs) == []
        assert detect_author_year_xrefs(sents, refs, rules=False) == []
        assert [x.xref_id for x in detect_author_year_xrefs(sents, refs, rules=True)] == with_rules

    def test_a_reference_both_readings_place_is_linked_either_way(self):
        refs = [_ref(1, "Okafor, C., & Lund, K.", title="A"), _ref(2, "Brandt, H.", title="B")]
        sents = [_sent(0, "As shown (Okafor & Lund, 2020) and (Brandt, 2020).")]

        assert [x.xref_id for x in detect_author_year_xrefs(sents, refs)] == [1, 2]
        assert [x.xref_id for x in detect_author_year_xrefs(sents, refs, rules=True)] == [1, 2]


class TestDuplicateReferences:
    """A work listed twice is one work: citing it is not ambiguous."""

    TITLE = "Gradient methods for sparse signal recovery"

    def test_listed_twice_links_first_entry(self):
        from bibr.structure.citation_matcher import match_with_ambiguous

        refs = [
            _ref(4, "Lindqvist, K.", title=self.TITLE),
            _ref(9, "Brandt, H.", title="Another paper entirely"),
            _ref(15, "Lindqvist, K.", title=self.TITLE),
        ]
        xrefs, ambiguous = match_with_ambiguous(
            [_sent(0, "As shown (Lindqvist, 2020).")], refs, rules=True
        )
        assert [x.xref_id for x in xrefs] == [4]
        assert ambiguous == []

    def test_case_and_diacritics_do_not_hide_a_repeat(self):
        refs = [
            _ref(1, "Müller, K.", title=self.TITLE),
            _ref(2, "MULLER, K.", title=self.TITLE.upper()),
        ]
        sents = [_sent(0, "As shown (Muller, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_different_titles_stay_ambiguous(self):
        from bibr.structure.citation_matcher import match_with_ambiguous

        refs = [
            _ref(1, "Lindqvist, K.", title=self.TITLE),
            _ref(2, "Lindqvist, K.", title="A second study by the same author"),
        ]
        xrefs, ambiguous = match_with_ambiguous(
            [_sent(0, "As shown (Lindqvist, 2020).")], refs, rules=True
        )
        assert xrefs == []
        assert ambiguous[0].candidate_bib_ids == [1, 2]

    def test_entries_without_a_title_are_not_merged(self):
        refs = [_ref(1, "Lindqvist, K."), _ref(2, "Lindqvist, K.")]
        out = _rule_xrefs([_sent(0, "As shown (Lindqvist, 2020).")], refs)
        assert out == []

    def test_repeat_under_another_year_suffix_stays_citable_by_it(self):
        refs = [
            _ref(1, "Lindqvist, K.", year_suffix="a", title=self.TITLE),
            _ref(2, "Lindqvist, K.", year_suffix="b", title=self.TITLE),
        ]
        sents = [
            _sent(0, "As shown (Lindqvist, 2020a) here."),
            _sent(1, "As shown (Lindqvist, 2020b) here."),
        ]
        out = _rule_xrefs(sents, refs)
        assert [(x.text_id, x.xref_id) for x in out] == [(0, 1), (1, 2)]

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            # The first 40 characters are the same; the number that tells the
            # reports apart comes after them.
            (
                "Weekly outbreak situation report number 51",
                "Weekly outbreak situation report number 72",
            ),
            (
                "Surveillance of respiratory infections in the clinic, Part I",
                "Surveillance of respiratory infections in the clinic, Part II",
            ),
            (
                "Surveillance of respiratory infections in the clinic: methods",
                "Surveillance of respiratory infections in the clinic: results",
            ),
        ],
    )
    def test_titles_that_differ_after_the_first_forty_characters_are_two_works(self, first, second):
        from bibr.structure.citation_matcher import match_with_ambiguous

        refs = [_ref(1, "Lindqvist, K.", title=first), _ref(2, "Lindqvist, K.", title=second)]
        xrefs, ambiguous = match_with_ambiguous(
            [_sent(0, "As shown (Lindqvist, 2020).")], refs, rules=True
        )
        assert xrefs == []
        assert ambiguous[0].candidate_bib_ids == [1, 2]

    @pytest.mark.parametrize(
        "printed",
        [
            ({"volume": "12"}, {"volume": "13"}),
            ({"first_page": "101"}, {"first_page": "245"}),
            ({"last_page": "120"}, {"last_page": "260"}),
            ({"doi": "10.1000/abc.1"}, {"doi": "10.1000/abc.2"}),
            ({"edition": "2nd"}, {"edition": "3rd"}),
        ],
    )
    def test_one_title_with_another_volume_or_pages_is_two_works(self, printed):
        from bibr.structure.citation_matcher import match_with_ambiguous

        first, second = printed
        refs = [
            _ref(1, "Lindqvist, K.", title=self.TITLE, **first),
            _ref(2, "Lindqvist, K.", title=self.TITLE, **second),
        ]
        xrefs, ambiguous = match_with_ambiguous(
            [_sent(0, "As shown (Lindqvist, 2020).")], refs, rules=True
        )
        assert xrefs == []
        assert ambiguous[0].candidate_bib_ids == [1, 2]

    def test_a_volume_one_entry_prints_and_the_other_leaves_out_does_not_part_them(self):
        refs = [
            _ref(1, "Lindqvist, K.", title=self.TITLE, volume="12", first_page="101"),
            _ref(2, "Lindqvist, K.", title=self.TITLE),
        ]
        sents = [_sent(0, "As shown (Lindqvist, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_the_same_work_printed_with_other_punctuation_is_one_work(self):
        refs = [
            _ref(1, "Lindqvist, K.", title=self.TITLE, volume="12", first_page="101"),
            _ref(2, "Lindqvist K", title=self.TITLE + ".", volume="12", first_page="101"),
        ]
        sents = [_sent(0, "As shown (Lindqvist, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    REWORDED = {"volume": "10", "first_page": "43"}

    def test_a_repeat_in_other_words_is_one_work(self):
        refs = [
            _ref(
                1,
                "Lindqvist K.S, Brandt H., and Okafor",
                title="Speed vs. accuracy? A study of signal recovery",
                last_page="68",
                **self.REWORDED,
            ),
            _ref(
                2,
                "Lindqvist, K. S., Brandt, H., & Okafor, D. I.",
                title="Speed versus accuracy? A study of signal recovery",
                issue="1",
                **self.REWORDED,
            ),
        ]
        sents = [_sent(0, "As shown (Lindqvist et al., 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    @pytest.mark.parametrize(
        ("title", "fields"),
        [
            # another part, another page, another short text on the same page
            ("Speed versus accuracy? A study of signal recovery 2", REWORDED),
            ("Speed versus accuracy? A study of signal recovery", {**REWORDED, "first_page": "69"}),
            ("A letter on the use of models", REWORDED),
            # nothing but a similar title says that it is the same
            ("Speed versus accuracy? A study of signal recovery", {}),
        ],
    )
    def test_another_work_of_the_same_authors_and_year_is_no_repeat(self, title, fields):
        refs = [
            _ref(
                1,
                "Lindqvist, K., Brandt, H., & Okafor, D.",
                title="Speed vs. accuracy? A study of signal recovery",
                **self.REWORDED,
            ),
            _ref(2, "Lindqvist, K., Brandt, H., & Okafor, D.", title=title, **fields),
        ]
        sents = [_sent(0, "As shown (Lindqvist et al., 2020) here.")]
        assert _rule_xrefs(sents, refs) == []

    @pytest.mark.parametrize(
        ("title_a", "title_b"),
        [
            ("", ""),
            ("   ", "..."),
            ("1234", "1234"),
            ("n/a", "n/a"),
            ("", "Speed vs. accuracy? A study of signal recovery"),
        ],
    )
    def test_empty_or_uninformative_titles_do_not_tie_break_as_same_work(self, title_a, title_b):
        refs = [
            _ref(1, "Lindqvist, K., Brandt, H., & Okafor, D.", title=title_a, **self.REWORDED),
            _ref(2, "Lindqvist, K., Brandt, H., & Okafor, D.", title=title_b, **self.REWORDED),
        ]
        sents = [_sent(0, "As shown (Lindqvist et al., 2020) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_doi_suffix_punctuation_is_preserved_in_duplicate_work_check(self):
        # 10.1234/a-b and 10.1234/ab are distinct DOIs and must NOT match as one work
        # (even when volume and first_page also agree).
        title_a = "Speed vs. accuracy? A study of signal recovery"
        title_b = "Speed versus accuracy? A study of signal recovery"
        distinct_doi_refs = [
            _ref(
                1,
                "Lindqvist, K., Brandt, H., & Okafor, D.",
                title=title_a,
                doi="10.1234/a-b",
                **self.REWORDED,
            ),
            _ref(
                2,
                "Lindqvist, K., Brandt, H., & Okafor, D.",
                title=title_b,
                doi="10.1234/ab",
                **self.REWORDED,
            ),
        ]
        sents = [_sent(0, "As shown (Lindqvist et al., 2020) here.")]
        assert _rule_xrefs(sents, distinct_doi_refs) == []

        # Also rejected when DOI is the only evidence (no volume/page).
        doi_only_distinct_refs = [
            _ref(1, "Lindqvist, K., Brandt, H., & Okafor, D.", title=title_a, doi="10.1234/a-b"),
            _ref(2, "Lindqvist, K., Brandt, H., & Okafor, D.", title=title_b, doi="10.1234/ab"),
        ]
        assert _rule_xrefs(sents, doi_only_distinct_refs) == []

        # Normalized forms of the same DOI (URL/prefix/case/trailing period) DO match.
        same_doi_refs = [
            _ref(
                1,
                "Lindqvist, K., Brandt, H., & Okafor, D.",
                title=title_a,
                doi="https://doi.org/10.1234/A-B.",
            ),
            _ref(
                2,
                "Lindqvist, K., Brandt, H., & Okafor, D.",
                title=title_b,
                doi="doi:10.1234/a-b",
            ),
        ]
        assert [x.xref_id for x in _rule_xrefs(sents, same_doi_refs)] == [1]

    @pytest.mark.parametrize(
        ("container_a", "container_b", "should_link"),
        [
            ("Journal of Experimental Psychology", "Nature Neuroscience", False),
            ("Nature", "Nature Neuroscience", False),
            ("Physical Review A", "Physical Review B", False),
            ("Journal of Cognitive Neuroscience", "J. Cogn. Neurosci.", True),
            ("Proceedings of the National Academy of Sciences", "PNAS", True),
            ("JAMA: The Journal of the American Medical Association", "JAMA", True),
            ("Nature (London)", "Nature", True),
            ("Nature", None, True),
        ],
    )
    def test_volume_page_tie_break_requires_compatible_containers(
        self, container_a, container_b, should_link
    ):
        refs = [
            _ref(
                1,
                "Lindqvist, K., Brandt, H., & Okafor, D.",
                title="Speed vs. accuracy? A study of signal recovery",
                container=container_a,
                **self.REWORDED,
            ),
            _ref(
                2,
                "Lindqvist, K., Brandt, H., & Okafor, D.",
                title="Speed versus accuracy? A study of signal recovery",
                container=container_b,
                **self.REWORDED,
            ),
        ]
        sents = [_sent(0, "As shown (Lindqvist et al., 2020) here.")]
        got = [x.xref_id for x in _rule_xrefs(sents, refs)]
        assert got == ([1] if should_link else [])

    @pytest.mark.parametrize(
        ("third_overrides", "second_overrides", "should_link"),
        [
            # Entry 1 omits issue; entries 2 and 3 disagree (issue "1" vs "2") -> nontransitive!
            ({"issue": "2"}, {"issue": "1"}, False),
            # Entry 1 omits container; entries 2 and 3 disagree ("Nature" vs "Science")!
            ({"container": "Science"}, {"container": "Nature"}, False),
            # All three are pairwise compatible -> links to entry 1.
            (
                {"container": "J. Cogn. Neurosci."},
                {"container": "Journal of Cognitive Neuroscience"},
                True,
            ),
        ],
    )
    def test_three_way_tie_requires_pairwise_consistency_across_all_winners(
        self, third_overrides, second_overrides, should_link
    ):
        refs = [
            _ref(
                1,
                "Lindqvist K.S, Brandt H., and Okafor",
                title="Speed vs. accuracy? A study of signal recovery",
                **self.REWORDED,
            ),
            _ref(
                2,
                "Lindqvist, K. S., Brandt, H., & Okafor, D. I.",
                title="Speed versus accuracy? A study of signal recovery",
                **self.REWORDED,
                **second_overrides,
            ),
            _ref(
                3,
                "Lindqvist, K., Brandt, H., & Okafor, D.",
                title="Speed versus accuracy? A study of signal recovery!",
                **self.REWORDED,
                **third_overrides,
            ),
        ]
        sents = [_sent(0, "As shown (Lindqvist et al., 2020) here.")]
        got = [x.xref_id for x in _rule_xrefs(sents, refs)]
        assert got == ([1] if should_link else [])

    def test_index_keeps_every_entry_in_refs_list(self):
        from bibr.structure.citation_matcher import _build_ref_index

        refs, by_year, _ = _build_ref_index(
            [
                _ref(1, "Lindqvist, K.", title=self.TITLE),
                _ref(2, "Lindqvist, K.", title=self.TITLE),
            ],
            rules=True,
        )
        assert [r.bib_id for r in refs] == [1, 2]
        assert [r.bib_id for r in by_year[(2020, None)]] == [1]


class TestTieBreak:
    """Same first family and year: the author count and order can still settle it."""

    def test_et_al_takes_the_reference_with_three_or_more_authors(self):
        refs = [
            _ref(1, "Okafor, C., & Lund, K.", title="Two authors"),
            _ref(2, "Okafor, C., Lund, K., & Brandt, H.", title="Three authors"),
        ]
        sents = [_sent(0, "As Okafor et al. (2020) showed, this holds.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [2]

    def test_et_al_between_two_long_lists_stays_ambiguous(self):
        refs = [
            _ref(1, "Okafor, C., Lund, K., & Brandt, H.", title="Three authors"),
            _ref(2, "Okafor, C., Lund, K., Brandt, H., & Sato, M.", title="Four authors"),
        ]
        sents = [_sent(0, "As Okafor et al. (2020) showed, this holds.")]
        assert _rule_xrefs(sents, refs) == []

    def test_cited_order_follows_listed_order(self):
        refs = [
            _ref(1, "Okafor, C., & Lund, K.", title="Okafor first"),
            _ref(2, "Lund, K., & Okafor, C.", title="Lund first"),
        ]
        sents = [_sent(0, "As shown (Lund & Okafor, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [2]

    def test_equal_fit_stays_ambiguous(self):
        refs = [
            _ref(1, "Okafor, C., & Lund, K.", title="First paper"),
            _ref(2, "Okafor, C., & Lund, K.", title="Second paper"),
        ]
        sents = [_sent(0, "As shown (Okafor & Lund, 2020) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_one_cited_family_needs_a_single_author_reference(self):
        from bibr.structure import citation_matcher as cm

        refs = [
            _ref(1, "Okafor, C., & Lund, K.", title="Two authors"),
            _ref(2, "Okafor, C.", title="One author"),
        ]
        _r, by_year, ip = cm._build_ref_index(refs, rules=True)
        cand = next(c for c in cm._find_candidates("As Okafor (2020) showed,", 1) if c.year == 2020)
        ref, tied = cm._match(cand, by_year, ip, rules=True)
        assert ref is not None and ref.bib_id == 2
        assert tied == []

    def test_the_reference_led_by_the_first_cited_family_wins(self):
        # Both organisation names end in "Education", the key a second cited
        # word shares with each; only one begins with the first cited name.
        refs = [
            _ref(1, "Greenfield Digital Education", title="Lessons from remote teaching"),
            _ref(2, "Harbor Ad Hoc Committee on Learning Education", title="Report"),
        ]
        sents = [_sent(0, "As reported (Greenfield Digital Education, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_two_references_led_by_the_first_cited_family_are_ranked_by_fit(self):
        refs = [
            _ref(1, "Okafor Chidi, Lund Karl, Brandt Hana", title="Three authors"),
            _ref(2, "Okafor Dayo, Lund Karl", title="Two authors"),
        ]
        sents = [_sent(0, "As shown (Okafor & Lund, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [2]

    def test_one_cited_family_with_no_single_author_reference_stays_ambiguous(self):
        refs = [
            _ref(1, "Okafor, C., & Lund, K.", title="Pair one"),
            _ref(2, "Okafor, D., & Brandt, H.", title="Pair two"),
        ]
        sents = [_sent(0, "As Okafor (2020) showed, this holds.")]
        assert _rule_xrefs(sents, refs) == []


class TestAndOthersMarkers:
    """ "et al." is written many ways, and each of them says more than one author."""

    _REFS = [
        _ref(1, "Okafor, C.", year=2016, title="One author"),
        _ref(2, "Okafor, C., Lund, K., & Brandt, H.", year=2016, title="Three authors"),
    ]

    @pytest.mark.parametrize(
        "marker",
        [
            "et al.",
            "et. al.",
            "et.al.",
            "etal",
            "et\u00a0al.",
            "et\nal.",
            "et al",
            "y cols.",
            "y colaboradores",
            "e col.",
            "et coll.",
            "und Kollegen",
            "dkk.",
            "ve ark.",
            "and colleagues",
            "and others",
        ],
    )
    def test_the_marker_takes_the_reference_with_several_authors(self, marker):
        sents = [_sent(0, f"As shown (Okafor {marker}, 2016) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, self._REFS)] == [2]

    def test_a_bare_citation_still_takes_the_single_author_reference(self):
        sents = [_sent(0, "As shown (Okafor, 2016) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, self._REFS)] == [1]

    def test_a_narrative_citation_still_takes_the_single_author_reference(self):
        sents = [_sent(0, "As Okafor (2016) showed, this holds.")]
        assert [x.xref_id for x in _rule_xrefs(sents, self._REFS)] == [1]

    @pytest.mark.parametrize("name", ["Park J.", "J. Park", "Park J.-S.", "J. S. Park"])
    def test_printed_first_author_initials_can_settle_an_et_al_tie(self, name):
        refs = [
            _ref(1, "Park, D., Cole, C., & Brandt, H.", title="A"),
            _ref(2, "Park, J.-S., Chen, K., & Ford, H.", title="B"),
        ]
        sents = [_sent(0, f"As shown ({name} et al., 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [2]
        assert detect_author_year_xrefs(sents, refs) == []

    @pytest.mark.parametrize("first", ["Park, J.", "Park, J. L.", "Park"])
    def test_shared_or_missing_initials_leave_et_al_ambiguous(self, first):
        refs = [
            _ref(1, f"{first}, Cole, C., & Brandt, H.", title="A"),
            _ref(2, "Park, J.-S., Chen, K., & Ford, H.", title="B"),
        ]
        sents = [_sent(0, "As shown (Park J. et al., 2020) here.")]
        assert _rule_xrefs(sents, refs) == []

    @pytest.mark.parametrize("rest", [" et al.", ", et al.", ", Cole, C., et al."])
    def test_initials_decide_between_shortened_author_lists(self, rest):
        refs = [
            _ref(1, f"Park, S.{rest}", title="A"),
            _ref(2, f"Park, J.{rest}", title="B"),
        ]
        sents = [_sent(0, "As shown (Park J. et al., 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [2]

    @pytest.mark.parametrize(
        ("cited", "expected"),
        [("Park et al., 2020", 2), ("Park, 2020", 1), ("Park & Cole, 2020", 3)],
    )
    def test_a_list_closed_by_et_al_has_more_authors_than_it_names(self, cited, expected):
        refs = [
            _ref(1, "Park, J.", title="A"),
            _ref(2, "Park, J. et al.", title="B"),
            _ref(3, "Park, J., & Cole, C.", title="C"),
            _ref(4, "Park, J., Cole, C., et al.", title="D"),
        ]
        if expected != 3:
            refs = refs[:3]
        sents = [_sent(0, f"As shown ({cited}) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [expected]

    def test_duplicate_surnames_on_a_long_team_do_not_add_author_matches(self):
        refs = [
            _ref(1, "Hill J, Park S, Lee M, Lee J, Lee A", title="A"),
            _ref(2, "Lee J, Hill D", title="B"),
        ]
        sents = [_sent(0, "As shown (Lee & Hill, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [2]

    def test_words_after_the_name_that_are_no_marker_decline_the_single_author_win(self):
        # "Okafor, C." might be a reference to the three-author work or to the
        # one-author work: the initial after the name settles nothing.
        sents = [_sent(0, "As shown (Okafor, C., 2016) here.")]
        assert _rule_xrefs(sents, self._REFS) == []

    def test_the_page_after_the_year_is_no_word_after_the_name(self):
        sents = [_sent(0, "As shown (Okafor, 2016, p. 12) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, self._REFS)] == [1]

    def test_the_words_before_the_name_are_no_word_after_it(self):
        sents = [_sent(0, "As shown (see also Okafor, 2016) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, self._REFS)] == [1]

    def test_off_by_default_only_the_literal_et_al_counts(self):
        from bibr.structure import citation_matcher as cm

        (plain,) = cm._find_candidates("As (Okafor etal, 2016).", 1)
        (rules,) = cm._find_candidates("As (Okafor etal, 2016).", 1, rules=True)
        assert (plain.has_et_al, rules.has_et_al) == (False, True)
        (literal,) = cm._find_candidates("As (Okafor et al., 2016).", 1)
        assert literal.has_et_al is True

    def test_et_al_inside_a_word_is_no_marker(self):
        from bibr.structure import citation_matcher as cm

        (cand,) = cm._find_candidates("As (Ostetalova, 2016) said.", 1, rules=True)
        assert cand.has_et_al is False


class TestLooseFamilyMatch:
    """Prefix reading of a family name, tried only when no exact key matches."""

    def test_family_given_entry_is_reached_by_its_family(self):
        refs = [_ref(1, "Okafor Chidi, Lund Karl, Brandt Hana", title="A")]
        sents = [_sent(0, "As shown (Okafor et al., 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_spaces_and_hyphens_do_not_matter(self):
        refs = [_ref(1, "Hernandez Lopez, M.", title="A"), _ref(2, "Brandt, H.", title="B")]
        sents = [_sent(0, "As shown (Hernandez-Lopez, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_prefix_needs_four_characters_on_both_sides(self):
        refs = [_ref(1, "Leeuwen, A.", title="A"), _ref(2, "Lindqvist, K.", title="B")]
        sents = [_sent(0, "As shown (Lee, 2020) and (Li, 2020) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_exact_key_wins_over_a_longer_name(self):
        refs = [_ref(1, "Lundgren, K.", title="A"), _ref(2, "Lund, K.", title="B")]
        sents = [_sent(0, "As shown (Lund, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [2]

    def test_tie_between_loose_matches_links_nothing_and_offers_no_shortlist(self):
        from bibr.structure.citation_matcher import match_with_ambiguous

        refs = [
            _ref(1, "Okafor Chidi, Lund Karl", title="A"),
            _ref(2, "Okafor Dayo, Lund Karl", title="B"),
        ]
        xrefs, ambiguous = match_with_ambiguous(
            [_sent(0, "As shown (Okafor & Lund, 2020).")], refs, rules=True
        )
        assert xrefs == []
        assert ambiguous == []

    def test_author_count_still_breaks_a_loose_tie(self):
        refs = [
            _ref(1, "Okafor Chidi, Lund Karl", title="A"),
            _ref(2, "Okafor Dayo", title="B"),
        ]
        sents = [_sent(0, "As Okafor (2020) showed, this holds.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [2]


class TestFuzzyFamilyMatch:
    """A misspelt family links when one reference of the exact year is close."""

    def test_close_spelling_links(self):
        refs = [_ref(1, "Kowalczyk, A.", title="A"), _ref(2, "Brandt, H.", title="B")]
        sents = [_sent(0, "As shown (Kowalchyk, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_year_must_be_exact(self):
        refs = [_ref(1, "Kowalczyk, A.", year=2019, title="A")]
        sents = [_sent(0, "As shown (Kowalchyk, 2020) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_short_names_are_never_fuzzy(self):
        refs = [_ref(1, "Smith, A.", title="A")]
        sents = [_sent(0, "As shown (Smyth, 2020) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_dissimilar_names_do_not_link(self):
        refs = [_ref(1, "Kowalczyk, A.", title="A")]
        sents = [_sent(0, "As shown (Kowalski, 2020) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_two_close_references_link_nothing_and_offer_no_shortlist(self):
        from bibr.structure.citation_matcher import match_with_ambiguous

        refs = [_ref(1, "Nakamura, K.", title="A"), _ref(2, "Nakamora, T.", title="B")]
        xrefs, ambiguous = match_with_ambiguous(
            [_sent(0, "As shown (Nakamara, 2020).")], refs, rules=True
        )
        assert xrefs == []
        assert ambiguous == []

    def test_a_better_exact_candidate_is_not_overridden(self):
        refs = [_ref(1, "Nakamura, K.", title="A"), _ref(2, "Nakamora, T.", title="B")]
        sents = [_sent(0, "As shown (Nakamura, 2020) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]


class TestLooseLinksNeedAWholeName:
    """A name that opens, ends or looks like another's is another's."""

    @pytest.mark.parametrize(
        ("cited", "listed"),
        [
            ("John", "Johnson, A."),
            ("Johnson", "John, A."),
            ("Park", "Parker, S."),
            ("Rose", "Rosenberg, T."),
            ("March", "Marchant, T."),
            ("Gold", "Goldberg, T."),
            ("Kant", "Kanter, T."),
        ],
    )
    def test_a_name_is_not_the_opening_letters_of_a_longer_one(self, cited, listed):
        refs = [_ref(1, listed, year=2016, title="A")]
        sents = [_sent(0, f"As shown ({cited}, 2016) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_a_first_author_with_et_al_is_not_the_opening_letters_of_a_name(self):
        refs = [_ref(1, "John, A., Lee, B., & Kim, C.", year=2016, title="A")]
        sents = [_sent(0, "As shown (Johnson et al., 2016) here.")]
        assert _rule_xrefs(sents, refs) == []

    @pytest.mark.parametrize(
        ("cited", "listed"),
        [
            ("European Commission", "Commission on Human Rights"),
            ("Health Council", "Ministry of Health"),
            ("Education Commission", "Department of Education"),
        ],
    )
    def test_a_body_is_not_the_last_words_of_another(self, cited, listed):
        refs = [_ref(1, listed, year=2016, title="A")]
        sents = [_sent(0, f"As shown ({cited}, 2016) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_a_listed_family_given_entry_is_reached_by_its_whole_family(self):
        refs = [_ref(1, "Berg Anna, Lund Karl", year=2016, title="A")]
        sents = [_sent(0, "As shown (Berg & Lund, 2016) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_a_name_printed_with_other_spaces_or_hyphens_is_the_same_name(self):
        refs = [_ref(1, "Hernandez Lopez, M.", year=2016, title="A")]
        sents = [_sent(0, "As shown (Hernandez-Lopez, 2016) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_a_double_surname_is_reached_by_either_part_and_reaches_it(self):
        listed_whole = [_ref(1, "Hedman-Lagerlof, E.", year=2016, title="A")]
        listed_part = [_ref(1, "Lagerlof, E.", year=2016, title="A")]
        assert [
            x.xref_id for x in _rule_xrefs([_sent(0, "As (Lagerlof, 2016) said.")], listed_whole)
        ] == [1]
        assert [
            x.xref_id
            for x in _rule_xrefs([_sent(0, "As (Hedman-Lagerlof, 2016) said.")], listed_part)
        ] == [1]

    def test_a_short_part_does_not_stand_for_a_double_surname(self):
        refs = [_ref(1, "Kim, A.", year=2016, title="A")]
        sents = [_sent(0, "As shown (Kim-Lee, 2016) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_a_domain_name_is_reached_by_its_first_label(self):
        refs = [_ref(1, "Calculator.net", year=2016, title="")]
        sents = [_sent(0, "As shown (Calculator, 2016) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [1]

    def test_off_by_default_none_of_the_loose_readings_apply(self):
        refs = [_ref(1, "Berg Anna", year=2016, title="A")]
        sents = [_sent(0, "As shown (Berg, 2016) here.")]
        assert detect_author_year_xrefs(sents, refs) == []


class TestLooseLinkEvidence:
    """A link read loosely says so, and vouches for itself less."""

    @staticmethod
    def _candidate(text, refs):
        _xrefs, _amb, candidates = match_with_candidates([_sent(0, text)], refs, rules=True)
        (candidate,) = [c for c in candidates if c.accepted]
        return candidate

    def test_exact_link_keeps_its_evidence_and_confidence(self):
        refs = [_ref(1, "Okafor, C.", year=2016, title="A")]
        candidate = self._candidate("As shown (Okafor, 2016) here.", refs)
        assert candidate.evidence == ("family_match", "year_match")
        assert candidate.confidence == 0.95

    def test_prefix_link_has_its_own_evidence_and_a_lower_confidence(self):
        refs = [_ref(1, "Berg Anna", year=2016, title="A")]
        candidate = self._candidate("As shown (Berg, 2016) here.", refs)
        assert candidate.evidence == ("family_prefix_match", "year_match")
        assert candidate.confidence == 0.8

    def test_fuzzy_link_has_its_own_evidence_and_the_lowest_confidence(self):
        refs = [_ref(1, "Kowalczyk, A.", year=2016, title="A")]
        candidate = self._candidate("As shown (Kowalchyk, 2016) here.", refs)
        assert candidate.evidence == ("family_fuzzy_match", "year_match")
        assert candidate.confidence == 0.7

    def test_tie_break_link_says_so(self):
        refs = [
            _ref(1, "Okafor, C., & Lund, K.", year=2016, title="Two authors"),
            _ref(2, "Okafor, C., Lund, K., & Brandt, H.", year=2016, title="Three authors"),
        ]
        candidate = self._candidate("As Okafor et al. (2016) showed, this holds.", refs)
        assert candidate.evidence == ("family_match", "year_match", "author_list_tie_break")
        assert candidate.confidence == 0.9

    def test_a_name_listed_as_cited_under_another_year_is_not_guessed_at(self):
        # "Kowalchyk" is an author of the 2015 entry as spelt: the 2016 entry
        # is not that author's work with a typo.
        refs = [
            _ref(1, "Kowalchyk, B.", year=2015, title="A"),
            _ref(2, "Kowalczyk, A.", year=2016, title="B"),
        ]
        sents = [_sent(0, "As shown (Kowalchyk, 2016) here.")]
        assert _rule_xrefs(sents, refs) == []

    def test_a_second_cited_author_vouches_for_the_spelling(self):
        refs = [
            _ref(1, "Kowalchyk, B.", year=2015, title="A"),
            _ref(2, "Kowalczyk, A., & Lund, K.", year=2016, title="B"),
        ]
        sents = [_sent(0, "As shown (Kowalchyk & Lund, 2016) here.")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [2]


def test_the_authors_named_are_the_first_of_their_work():
    # The work of 2025a also has a Müller, further down its list.
    refs = [
        _ref(1, "Brand, M., Antons, S., Fineberg, N., Müller, A.", year=2025, year_suffix="a"),
        _ref(2, "Brand, M., Müller, A., Wegmann, E., Antons, S.", year=2025, year_suffix="b"),
    ]
    text = "It holds (Brand, Antons, et al., 2025; Brand, Müller, et al., 2025)."
    assert [x.xref_id for x in _rule_xrefs([_sent(0, text)], refs)] == [1, 2]
    assert _rule_xrefs([_sent(0, "It holds (Brand et al., 2025).")], refs) == []


class TestLettersOnlyInTheList:
    """The list prints "2025a" and "2025b", the text only "2025"."""

    REFS = [
        _ref(1, "Li, J., Zhang, K., Bo, C.", year=2025),
        _ref(2, "Zhang, K., Yang, Y., Li, Y.", year=2025, year_suffix="a"),
        _ref(3, "Zhang, T., Li, J., Pan, X.", year=2025, year_suffix="b"),
        _ref(4, "Wu, A., Lu, B., Bo, C.", year=2024, year_suffix="e"),
    ]

    @pytest.mark.parametrize(
        ("text", "cited"),
        [
            ("It holds (Zhang K. et al., 2025; Wu et al., 2024).", [2, 4]),
            ("Zhang T. et al. (2025) agree.", [3]),
            ("It holds (Zhang et al., 2025b).", [3]),
            # Nothing tells the two apart, and the work of Li is neither.
            ("It holds (Zhang et al., 2025).", []),
            ("It holds (Wu et al., 2024a).", []),
        ],
    )
    def test_the_letter_is_looked_up(self, text, cited):
        assert [x.xref_id for x in _rule_xrefs([_sent(0, text)], self.REFS)] == cited

    def test_only_with_the_rules(self):
        sents = [_sent(0, "It holds (Wu et al., 2024).")]
        assert detect_author_year_xrefs(sents, self.REFS) == []

    def test_no_other_work_of_the_year_stands_in(self):
        cites = [(0, "Zhang et al., 2025")]
        assert resolve_citations_by_rules(cites, self.REFS) == [(0, "Zhang et al., 2025", ())]


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("As proposed by Eccles, 1985, it is slow.", ["Eccles, 1985"]),
        ("We follow Kornhuber and Deecke, 1965.", ["Kornhuber and Deecke, 1965"]),
        ("As reported in Libet et al. 1983, it rose.", ["Libet et al. 1983"]),
        ("Libet et al.’s, 1983 study is known.", ["Libet et al.’s, 1983"]),
        # The end of a group whose start is lost.
        ("Libet et al., 1983; Eccles, 1985).", ["Libet et al., 1983", "Eccles, 1985"]),
        # Another year, other names, further names, and what is no citation.
        ("As proposed by Eccles, 1986, it is slow.", []),
        ("As proposed by Popper, 1985, it is slow.", []),
        ("We follow Eccles and Popper, 1985.", []),
        ("The Eccles 1985 lecture was long.", []),
        ("It ran from Eccles, 1985-1987, on.", []),
        ("It was 3 (Eccles, 1985) or [Eccles, 1985].", []),
        # A date, and an author of that name.
        ("Data were collected in May, 2020 at two sites.", []),
        ("They were seen from March to early May, 2020 at two sites.", []),
        ("The first was seen on 3 May, 2020 in one town.", []),
        ("The study started May, 2020 in one town.", []),
        ("As proposed by May, 2020 was the year of the change.", []),
        ("We follow May, 2020.", ["May, 2020"]),
    ],
)
def test_a_citation_outside_parentheses(text, cited):
    refs = [
        _ref(4, "May, A. B.", year=2020),
        _ref(1, "Eccles, J. C.", year=1985),
        _ref(2, "Kornhuber, H. H., & Deecke, L.", year=1965),
        _ref(3, "Libet, B., Gleason, C. A., Wright, E. W., & Pearl, D. K.", year=1983),
    ]
    found = match_running_citations([_sent(0, text)], refs)
    assert [c.raw for c in found] == cited
    assert [text[c.start : c.end] for c in found] == cited


@pytest.mark.parametrize(
    ("name", "authors"),
    [
        ("First et al.", "First, M. B., Gibbon, M., & Spitzer, R. L."),
        ("First & Gibbon", "First, M. B., & Gibbon, M."),
    ],
)
def test_a_common_word_can_be_the_name_of_an_author(name, authors):
    refs = [_ref(1, authors, year=2015)]
    for text in (f"We used the SCID ({name}, 2015).", f"{name} (2015) made it."):
        assert [x.xref_id for x in _rule_xrefs([_sent(0, text)], refs)] == [1]
    text = "First, Miller (2015) made it. Second, we (First, 2015) used it."
    refs.append(_ref(2, "Miller, A.", year=2015))
    assert [x.xref_id for x in _rule_xrefs([_sent(0, text)], refs)] == [2]


def test_a_group_goes_on_behind_rows_of_another_section():
    refs = [_ref(1, "Alzard, A., Bo, C., Lu, D.", year=2025), _ref(2, "Nasr, Z.", year=2024)]
    sents = [
        _sent(0, "It matters (Alzard et al., 2025;"),
        _sent(1, "Received 11 August 2026 (Oslo)"),
        _sent(2, "Nasr, 2024)."),
    ]
    sents[1].section_id = 2
    assert [(x.text_id, x.xref_id) for x in _rule_xrefs(sents, refs)] == [(0, 1), (2, 2)]


@pytest.mark.parametrize(
    ("rows", "cited"),
    [
        # Works parted by commas.
        (["It helps (Lee 2020, Moser et al. 2021,", "Grant 2022)."], [(0, 1), (0, 2), (1, 3)]),
        # Two breaks, and only the bracket behind the last one.
        (
            ["It helps (Lee, 2020;", "Moser et al., 2021;", "Grant, 2022", ")."],
            [(0, 1), (1, 2), (2, 3)],
        ),
        # The rest of the group is no work.
        (["It helps (Lee, 2020;", "https://example.org) in all."], [(0, 1)]),
        # The parentheses are never closed.
        (["It helps (Lee, 2020;", "and so on.", "More.", "Even more.", "Grant, 2022)."], []),
    ],
)
def test_a_group_over_several_rows(rows, cited):
    refs = [
        _ref(1, "Lee, L.", year=2020),
        _ref(2, "Moser, H., Bo, C., & Lu, D.", year=2021),
        _ref(3, "Grant, B.", year=2022),
    ]
    sents = [_sent(i, row) for i, row in enumerate(rows)]
    found, _, candidates = match_with_candidates(sents, refs, rules=True)
    assert [(x.text_id, x.xref_id) for x in found] == cited
    assert all(rows[c.text_id][c.start : c.end] == c.raw for c in candidates)


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("As shown by X. Zhang et al. (2012).", [1]),
        ("It is so (X. Zhang et al., 2012; Y. Zhang et al., 2012).", [1, 2]),
        # Without the initial, or with that of nobody in the list.
        ("As shown by Zhang et al. (2012).", []),
        ("As shown by Q. Zhang et al. (2012).", []),
    ],
)
@pytest.mark.parametrize(
    "authors",
    [
        ("Zhang X, Kondra S, Ram J", "Zhang Y, Bocq M, Mall V"),
        ("Zhang, X., Kondra, S., & Ram, J.", "Zhang, Y., Bocq, M., & Mall, V."),
    ],
)
def test_the_initial_tells_two_authors_of_one_name_apart(authors, text, cited):
    refs = [_ref(n, names, year=2012) for n, names in enumerate(authors, 1)]
    assert [x.xref_id for x in _rule_xrefs([_sent(0, text)], refs)] == cited


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        # An accent set apart, and a name that goes on in lower case.
        ("It is spread (Villé ger et al., 2008).", [1]),
        ("It is spread (Al saleh et al., 2008).", [2]),
        ("It is spread (Villé gerard et al., 2008).", []),
        ("It is spread (Villé ger et al., 2009).", []),
    ],
)
def test_the_letters_of_a_split_name(text, cited):
    refs = [
        _ref(1, "Villéger, S., Mason, N. W. H., & Mouillot, D.", year=2008),
        _ref(2, "Al saleh, M., Asiri, B., & Bo, C.", year=2008),
    ]
    assert [x.xref_id for x in _rule_xrefs([_sent(0, text)], refs)] == cited


def test_a_colon_can_part_two_works():
    refs = [_ref(1, "Lee, L., Bo, C., & Lu, D.", year=2016), _ref(2, "Moser, H.", year=2022)]
    text = "It holds (Lee et al., 2016: Moser, 2022)."
    assert [x.xref_id for x in _rule_xrefs([_sent(0, text)], refs)] == [1, 2]


@pytest.mark.parametrize(
    ("authors", "families"),
    [
        ("Reis JB, Schirmer SC, et al., Krüger RH", ["Reis", "Schirmer", "Krüger"]),
        ("Harrell FE Jr, Lee KL, Mark DB", ["Harrell", "Lee", "Mark"]),
        ("Owens AP 3rd, Mackman N", ["Owens", "Mackman"]),
        ("Lee KL, Mark DB, STROBE Initiative", ["Lee", "Mark", "STROBE Initiative"]),
        # Family and initials are parts of their own here.
        ("Lee, K. L., Mark, D. B.", ["Lee", "Mark"]),
        ("World Health Organization", ["World Health Organization"]),
    ],
)
def test_a_list_of_names_with_a_part_of_another_form(authors, families):
    assert extract_families(authors, rules=True) == families


def test_a_jr_is_no_part_of_the_name():
    refs = [_ref(1, "Hagler DJ Jr, Hatton S, Cornejo MD", year=2019)]
    for name in ("Hagler", "Hagler Jr"):
        text = f"The images were prepared ({name} et al., 2019)."
        assert [x.xref_id for x in _rule_xrefs([_sent(0, text)], refs)] == [1]


@pytest.mark.parametrize(
    ("authors", "families"),
    [
        ("Idris, A., Z. Fu, and J.-P. de Ruiter", ["Idris", "Fu", "de Ruiter"]),
        ("X. Zhang, Y. Li, and B. T. T. Yeo", ["Zhang", "Li", "Yeo"]),
    ],
)
def test_names_with_their_initials_in_front(authors, families):
    assert extract_families(authors, rules=True) == families


def test_the_second_author_is_named_to_tell_two_works_apart():
    refs = [
        _ref(1, "Idris, A., T. P. Dekker, N. Lew", year=2019),
        _ref(2, "Idris, A., Z. Fu, E. Dam", year=2019),
    ]
    text = "It is so (Idris, Fu, et al. 2019; Idris, Dekker, et al. 2019)."
    assert [x.xref_id for x in _rule_xrefs([_sent(0, text)], refs)] == [2, 1]


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("Many say so (e.g., Lee, 2020; Moser & Bo, 2021.", [1, 2]),
        ("Many say so (e.g., Lee, 2020; Moser & Bo, 2021", []),
        ("Many (a bracket; Lee, 2020; and more.", []),
    ],
)
def test_a_group_whose_bracket_is_never_closed(text, cited):
    refs = [_ref(1, "Lee, L.", year=2020), _ref(2, "Moser, H., & Bo, C.", year=2021)]
    sents = [_sent(0, text), _sent(1, "The next sentence.")]
    found, _, candidates = match_with_candidates(sents, refs, rules=True)
    assert [x.xref_id for x in found] == cited
    assert all(text[c.start : c.end] == c.raw for c in candidates)


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("This is known (Fuller et al., 2021), as Fuller et al. (2021) say.", [1]),
        ("This is known (Lee & Moser, 2018).", [2]),
        # The list names one author and "et al."
        ("This is known (Novak et al., 2021).", [4]),
        # Two years apart, fewer authors, another author, or one author only.
        ("This is known (Fuller et al., 2022).", []),
        ("This is known (Fuller & Gibbs, 2021).", []),
        ("This is known (Muller et al., 2021).", []),
        ("This is known (Grant, 2021).", []),
        # The entry is cited by its own year, so the other work is not listed.
        ("This is known (Fuller et al., 2020; Fuller et al., 2021).", [1]),
    ],
)
def test_a_work_listed_under_the_next_year(text, cited):
    refs = [
        _ref(1, "Fuller, R., Gibbs, E., & Levin, R.", year=2020),
        _ref(2, "Lee, L., & Moser, H.", year=2019),
        _ref(3, "Grant, B.", year=2022),
        _ref(4, "Novak, P. et al.", year=2020),
    ]
    found, _, candidates = match_with_candidates([_sent(0, text)], refs, rules=True)
    assert list(dict.fromkeys(x.xref_id for x in found)) == cited
    for candidate in candidates:
        if "2021" in candidate.raw and candidate.accepted:
            assert candidate.evidence == ("family_match", "year_off_by_one")


class TestYearSuffix:
    def test_the_entry_with_the_letter_comes_first(self):
        refs = [
            _ref(1, "Linke, L., & Horst, G.", year=2024),
            _ref(2, "Linke, L., & Horst, G.", year=2024, year_suffix="b"),
        ]
        sents = [_sent(0, "It is so (Linke & Horst, 2024b).")]
        assert [x.xref_id for x in _rule_xrefs(sents, refs)] == [2]

    def test_suffix_disambiguation(self):
        refs = [
            _ref(1, "Greene, M., & Oliva, A.", year=2009, year_suffix="a"),
            _ref(2, "Greene, M., & Oliva, A.", year=2009, year_suffix="b"),
        ]
        sents = [_sent(0, "Following (Greene & Oliva, 2009b) closely.")]
        out = detect_author_year_xrefs(sents, refs)
        assert len(out) == 1
        assert out[0].xref_id == 2


class TestMultiYearCite:
    def test_long_group_keeps_all_short_works(self):
        refs = [_ref(i, "Reynolds, J.", year=1990 + i) for i in range(1, 34)]
        works = "; ".join(f"Reynolds, {r.year}" for r in refs)
        assert len(works) > 500
        out = detect_author_year_xrefs([_sent(0, f"Reported elsewhere ({works}).")], refs)
        assert [x.xref_id for x in out] == [r.bib_id for r in refs]

    def test_group_across_column_break_anchors_complete_works_locally(self):
        refs = [
            _ref(1, "Grant, B.", year=2009),
            _ref(2, "Lee, L., & Hale, C.", year=2011),
            _ref(3, "Moser, H.", year=2015),
        ]
        left = _sent(3, "As seen (Grant, 2009; Lee &")
        right = _sent(7, "Hale, 2011; Moser, 2015), this holds.")
        xrefs, _, candidates = match_with_candidates([left, right], refs)
        # "Lee & Hale" is cut in two and linked where its year stands.
        assert [(x.text_id, x.xref_id) for x in xrefs] == [(3, 1), (7, 2), (7, 3)]
        texts = {3: left.text, 7: right.text}
        assert all(texts[c.text_id][c.start : c.end] == c.raw for c in candidates)

    def test_unrelated_open_and_close_are_not_grouped(self):
        refs = [_ref(1, "Grant, B.", year=2009), _ref(2, "Moser, H.", year=2015)]
        left = _sent(0, "As seen (Grant, 2009;")
        right = _sent(1, "Moser, 2015).")
        right.section_id = 2
        assert detect_author_year_xrefs([left, right], refs) == []
        right.section_id = 1
        assert detect_author_year_xrefs([left, right], refs)[1].contents == "Moser, 2015"
        assert detect_author_year_xrefs([left, _sent(1, "Moser, 2015.")], refs) == []

    @pytest.mark.parametrize("rules", [False, True])
    def test_comma_separated_works_link_their_own_names_and_years(self, rules):
        refs = [
            _ref(1, "Grant, B., Park, K., & Brown, N.", year=2009),
            _ref(2, "Grant, B., Park, K., & Brown, N.", year=2011),
            _ref(3, "Lee, L., & Hale, C.", year=2011),
            _ref(4, "Moser, H.", year=2015),
        ]
        sent = _sent(0, "As seen (Grant et al. 2009, Lee and Hale 2011, and Moser, 2015).")
        xrefs, _, candidates = match_with_candidates([sent], refs, rules=rules)
        assert {x.xref_id: x.contents for x in xrefs} == {
            1: "Grant et al. 2009",
            3: "Lee and Hale 2011",
            4: "Moser, 2015",
        }
        assert all(sent.text[c.start : c.end] == c.raw for c in candidates)

    def test_year_lists_suffixes_and_coauthors_stay_together_before_new_work(self):
        refs = [
            _ref(1, "Grant, B.", year=2009),
            _ref(2, "Grant, B.", year=2011, year_suffix="a"),
            _ref(3, "Grant, B.", year=2011, year_suffix="b"),
            _ref(4, "Lee, J., Park, K., & Hill, T.", year=2014),
        ]
        sent = _sent(0, "As seen (Grant, 2009, 2011a, b, Lee, Park, & Hill, 2014, p. 21).")
        xrefs = detect_author_year_xrefs([sent], refs)
        assert {x.xref_id: x.contents for x in xrefs} == {
            1: "Grant, 2009, 2011a, b",
            2: "Grant, 2009, 2011a, b",
            3: "Grant, 2009, 2011a, b",
            4: "Lee, Park, & Hill, 2014, p. 21",
        }

    def test_comparisons_keep_names_with_the_right_year(self):
        refs = [
            _ref(1, "Grant, B.", year=2009),
            _ref(2, "Lee, L., & Hale, C.", year=2011),
            _ref(3, "Moser, H.", year=2015),
            _ref(4, "Grant, B.", year=2015),
        ]
        sent = _sent(
            0, "Several trials (Grant 2009 with children, Lee & Hale 2011, but see Moser 2015)."
        )
        xrefs = detect_author_year_xrefs([sent], refs)
        assert [(x.xref_id, x.contents) for x in xrefs] == [
            (1, "Grant 2009"),
            (2, "Lee & Hale 2011"),
            (3, "Moser 2015"),
        ]

    def test_potter_1975_1976(self):
        refs = [
            _ref(1, "Potter, M.", year=1975),
            _ref(2, "Potter, M.", year=1976),
        ]
        sents = [_sent(0, "Within 100 ms the gist is gleaned (Potter, 1975, 1976).")]
        out = detect_author_year_xrefs(sents, refs)
        assert {x.xref_id for x in out} == {1, 2}


class TestNarrativeEtAl:
    """Old regex broke on 'Author et al. (Year)' because of '.' in prefix."""

    def test_simple(self):
        refs = [_ref(1, "Holmes, J., Smith, A., Brown, B.", year=2009)]
        sents = [_sent(0, "Following Holmes et al. (2009) closely we find.")]
        out = detect_author_year_xrefs(sents, refs)
        assert len(out) == 1 and out[0].xref_id == 1

    def test_two_in_one_sentence(self):
        refs = [
            _ref(1, "Xu, Y., Smith, A., Brown, B.", year=2001),
            _ref(2, "Kronbichler, M., Smith, A., Brown, B.", year=2009),
        ]
        sents = [_sent(0, "Findings of Xu et al. (2001) and Kronbichler et al. (2009) showed.")]
        out = detect_author_year_xrefs(sents, refs)
        assert {x.xref_id for x in out} == {1, 2}


class TestMultiWordFamily:
    def test_van_der(self):
        """Cite says 'Toorn' (last word); ref family is 'van der Toorn'."""
        refs = [_ref(1, "van der Toorn, J., Nail, L., Liviatan, J., & Jost, J.", year=2014)]
        sents = [
            _sent(0, "Recently, van der Toorn, Nail, Liviatan, and Jost (2014) showed evidence.")
        ]
        out = detect_author_year_xrefs(sents, refs)
        assert len(out) == 1 and out[0].xref_id == 1


class TestSentenceBoundary:
    def test_no_leak_across_period(self):
        """A previous sentence ending in capital word must not be picked up as
        the prefix for a narrative cite in the next sentence."""
        refs = [_ref(1, "Smith, J.", year=2020)]
        sents = [_sent(0, "X said Y. Then Smith (2020) found Z.")]
        out = detect_author_year_xrefs(sents, refs)
        assert len(out) == 1 and out[0].xref_id == 1


class TestContentsWhitespaceNormalized:
    """xref.contents must collapse line-wrap artifacts (\\r\\n / NBSP) the
    candidate span picked up from a hard-wrapped citation."""

    def test_crlf_wrapped_citation_collapsed(self):
        refs = [_ref(1, "Møller, A. P.", year=2006)]
        sents = [_sent(0, "Bird song complexity (Møller\r\net al., 2006) varies widely.")]
        out = detect_author_year_xrefs(sents, refs)
        assert len(out) == 1
        assert out[0].xref_id == 1
        assert "\r" not in out[0].contents and "\n" not in out[0].contents
        assert out[0].contents == "(Møller et al., 2006)"


class TestNoMatch:
    def test_unknown_author(self):
        refs = [_ref(1, "Smith, J.", year=2020)]
        sents = [_sent(0, "As shown (Unknown, 1999) this is rare.")]
        assert detect_author_year_xrefs(sents, refs) == []

    def test_year_mismatch(self):
        refs = [_ref(1, "Smith, J.", year=2020)]
        sents = [_sent(0, "Smith (2019) said something.")]
        assert detect_author_year_xrefs(sents, refs) == []


def test_long_multicite_paren_not_dropped():
    from bibr.structure import citation_matcher as cm

    # Real 216-char 7-work parenthetical (psych gold 0956797619890619, t19).
    s = (
        "These stereotypes are reflected in the statistics of texts "
        "(Caliskan, Bryson, & Narayanan, 2017), and like many other factors "
        "(Altmann & Steedman, 1988; Bicknell, Elman, Hare, McRae, & Kutas, 2010; "
        "Kuperberg & Jaeger, 2016; Marslen-Wilson, 1975; Nieuwland & Van Berkum, 2006; "
        "Tanenhaus, Spivey-Knowlton, Eberhard, & Sedivy, 1995; Traxler, 2014), "
        "language processing reflects them."
    )
    cands = cm._find_candidates(s, 19)
    fams = {f for c in cands for f in c.families}
    # 'Marslen-Wilson' sits inside the long (>200) paren; with the old cap it is dropped.
    assert "Marslen-Wilson" in fams
    assert any(c.year == 1975 for c in cands)


def test_narrative_year_paren_with_trailing_content():
    from bibr.structure import citation_matcher as cm

    s = "Sample sizes were based on power analyses following Finke et al. (2010; Study 1) and Ruiz-Rizzo et al. (2018; Study 2)."
    cands = cm._find_candidates(s, 63)
    by_year = {c.year: c for c in cands}
    assert 2010 in by_year and "Finke" in by_year[2010].families
    assert 2018 in by_year and "Ruiz-Rizzo" in by_year[2018].families


def test_narrative_multi_year_paren():
    from bibr.structure import citation_matcher as cm

    s = "This was shown by Smith (2010a, 2010b)."
    cands = cm._find_candidates(s, 1)
    years = sorted((c.year, c.year_suffix) for c in cands)
    assert (2010, "a") in years and (2010, "b") in years
    assert all("Smith" in c.families for c in cands)


def test_extra_year_re_ignores_non_year_numbers():
    from bibr.structure import citation_matcher as cm

    cands = cm._find_candidates("Jones (2010; n = 2500) found something.", 2)
    years = {c.year for c in cands}
    assert 2010 in years and 2500 not in years


def test_narrative_year_paren_with_colon_page():
    from bibr.structure import citation_matcher as cm

    cands = cm._find_candidates("Wells (1983: 76) observed that firms sought lower wages.", 1)
    assert any(c.year == 1983 and "Wells" in c.families for c in cands)


def test_narrative_curly_apostrophe_possessive():
    from bibr.structure import citation_matcher as cm

    c1 = cm._find_candidates("Drawing upon Clemens’ (2017) framework, the analysis proceeds.", 1)
    assert any(c.year == 2017 and any("Clemens" in f for f in c.families) for c in c1)
    c2 = cm._find_candidates("I run Andersson’s (2019) data and code to confirm.", 2)
    assert any(c.year == 2019 and any("Andersson" in f for f in c.families) for c in c2)


def test_separated_possessive_work_noun_resolves_unique_reference():
    from bibr.structure.citation_matcher import match_with_candidates

    refs = [_ref(32, "Lau, Ernst", year=1927)]
    sentence = _sent(
        41,
        "Ernst Lau's survey article (1927) on methods of youth psychology shows this.",
    )

    xrefs, ambiguous, candidates = match_with_candidates([sentence], refs)

    assert ambiguous == []
    assert [(xref.text_id, xref.xref_id) for xref in xrefs] == [(41, 32)]
    accepted = [candidate for candidate in candidates if candidate.accepted]
    assert len(accepted) == 1
    assert accepted[0].raw == "Ernst Lau's survey article (1927)"
    assert accepted[0].evidence == (
        "family_match",
        "year_match",
        "separated_possessive",
        "work_noun_bridge",
    )


def test_separated_possessive_same_family_year_remains_ambiguous():
    from bibr.structure.citation_matcher import match_with_candidates

    refs = [
        _ref(32, "Lau, Ernst", year=1927),
        _ref(33, "Lau, Hans", year=1927),
    ]

    xrefs, ambiguous, candidates = match_with_candidates(
        [_sent(41, "Lau's survey article (1927) established the method.")], refs
    )

    assert xrefs == []
    assert len(ambiguous) == 1
    assert ambiguous[0].candidate_bib_ids == [32, 33]
    assert len(candidates) == 1
    assert candidates[0].accepted is False
    assert candidates[0].bib_ids == (32, 33)
    assert candidates[0].rejection_reasons == ("ambiguous_same_surname_year",)
    assert "separated_possessive" in candidates[0].evidence


def test_separated_possessive_unmatched_work_form_is_receipted():
    from bibr.structure.citation_matcher import match_with_candidates

    xrefs, ambiguous, candidates = match_with_candidates(
        [_sent(7, "Meyer’s study (1927) addressed the question.")],
        [_ref(32, "Lau, Ernst", year=1927)],
    )

    assert xrefs == []
    assert ambiguous == []
    assert len(candidates) == 1
    assert candidates[0].accepted is False
    assert candidates[0].rejection_reasons == ("no_reference_match",)
    assert "separated_possessive" in candidates[0].evidence


def test_bare_year_and_non_work_possessive_forms_are_not_candidates():
    from bibr.structure import citation_matcher as cm

    surfaces = (
        "The archive opened (1927).",
        "Lau's laboratory (1927) stood nearby.",
        "The result x (1927) is not an equation citation.",
    )

    assert all(cm._find_candidates(surface, index) == [] for index, surface in enumerate(surfaces))


def test_curly_apostrophe_possessive_normalizes():
    """Curly-apostrophe possessives must normalize to bare family key."""
    from bibr.structure.citation_matcher import _family_keys_for

    # U+2019 trailing alone (e.g. "Clemens’")
    assert _family_keys_for("Clemens’") == {"clemens"}
    # U+2019 possessive ‘s’ (e.g. "Andersson’s")
    assert _family_keys_for("Andersson’s") == {"andersson"}
    # ASCII possessive still works
    assert _family_keys_for("Perruchet’s") == {"perruchet"}


def test_nested_group_cite_inner_parens():
    from bibr.structure import citation_matcher as cm

    # Nested group-cite: inner (YYYY) parens sit one level inside an outer group
    # paren "(Salter et al. (1969), Caves (1992), ...)". The narrative depth guard
    # must allow one level of nesting (econ gold ja.2009-14, t29).
    s = (
        "This is because, as mentioned by Oulton (1998), although the fact that labour "
        "productivity varies between plants and companies is well-known (Salter et al. (1969), "
        "Caves (1992), Green and Mayes (1991), Hart and Shipman (1992), and "
        "Lansbury and Mayes (1996a,b)), the shape of the distribution function differs."
    )
    pairs = {(tuple(c.families), c.year) for c in cm._find_candidates(s, 29)}
    assert (("Salter",), 1969) in pairs
    assert (("Caves",), 1992) in pairs
    assert (("Green", "Mayes"), 1991) in pairs
    assert (("Hart", "Shipman"), 1992) in pairs


class TestResolveCitationsByRules:
    """Tier 3 without an LLM: citation texts the sentence-level matcher left over."""

    def _resolve(self, refs, *texts):
        from bibr.structure.citation_matcher import resolve_citations_by_rules

        return resolve_citations_by_rules(list(enumerate(texts, start=10)), refs)

    def test_bare_author_year_without_parentheses(self):
        refs = [_ref(1, "Lindqvist, K., & Okafor, C.", year=2018, title="A")]
        assert self._resolve(refs, "Lindqvist & Okafor, 2018") == [
            (10, "Lindqvist & Okafor, 2018", (1,))
        ]

    def test_bracketed_and_narrative_forms(self):
        refs = [_ref(1, "Lindqvist, K.", year=2018, title="A"), _ref(2, "Brandt, H.", year=2019)]
        out = self._resolve(refs, "[Lindqvist, 2018]", "As Brandt (2019) found")
        assert [bib_ids for _t, _c, bib_ids in out] == [(1,), (2,)]

    def test_several_years_link_several_references(self):
        refs = [
            _ref(1, "Okafor, C.", year=2018, title="A"),
            _ref(2, "Okafor, C.", year=2019, title="B"),
            _ref(3, "Okafor, C.", year=2020, title="C"),
        ]
        assert self._resolve(refs, "Okafor, 2018, 2019")[0][2] == (1, 2)

    def test_secondary_source_links_the_work_read(self):
        refs = [
            _ref(1, "Mendoza, F., Valdivia, S., & Rojas, S.", year=2015, title="A"),
            _ref(2, "Harlow, C.", year=2010, title="B"),
        ]
        assert self._resolve(refs, "(Harlow, 2010, citado en Mendoza et al., 2015)")[0][2] == (1,)
        assert self._resolve(refs, "(Harlow, 2010, as cited in Mendoza et al., 2015)")[0][2] == (1,)

    def test_a_later_author_links_when_no_first_author_fits(self):
        from bibr.structure.citation_matcher import detect_author_year_xrefs

        refs = [_ref(1, "Okafor, C., & Brandt, H.", year=2018, title="A")]
        assert detect_author_year_xrefs([_sent(0, "As Brandt (2018) found.")], refs) == []
        assert self._resolve(refs, "Brandt (2018)")[0][2] == (1,)

    def test_a_later_author_shared_by_two_references_links_nothing(self):
        refs = [
            _ref(1, "Okafor, C., & Brandt, H.", year=2018, title="A"),
            _ref(2, "Lund, K., & Brandt, H.", year=2018, title="B"),
        ]
        assert self._resolve(refs, "Brandt (2018)")[0][2] == ()

    def test_organisation_cited_by_its_initials(self):
        refs = [
            _ref(1, "Bureau of Coastal Survey", year=2022, title="A"),
            _ref(2, "Council for Reef Studies", year=2022, title="B"),
            _ref(3, "Okafor, C.", year=2022, title="C"),
        ]
        out = self._resolve(refs, "(BCS, 2022)", "e.g., CfRS, 2022", "CRS (2022)")
        assert [bib_ids for _t, _c, bib_ids in out] == [(1,), (2,), (2,)]

    def test_initials_must_read_as_initials_and_be_unique(self):
        refs = [
            _ref(1, "Nguyen Giang, Pham Binh", year=2022, title="A"),
            _ref(2, "Bureau of Coastal Survey", year=2022, title="B"),
            _ref(3, "Board of Cartographic Studies", year=2022, title="C"),
            _ref(4, "Okafor", year=2022, title="D"),
        ]
        # lower-case "Ng", an ambiguous "BCS", and a one-word author link nothing
        out = self._resolve(refs, "Ng (2022)", "BCS (2022)", "OK (2022)")
        assert [bib_ids for _t, _c, bib_ids in out] == [(), (), ()]

    @pytest.mark.parametrize(
        ("cited", "listed"),
        [
            ("WHO", "Wang Hong Ou"),
            ("NHS", "Nguyen Hong Son"),
            ("AI", "Anna Ivanova"),
            ("BA", "Berg Anna"),
            ("SES", "Sa e Silva, J."),
        ],
    )
    def test_initials_do_not_reach_a_person(self, cited, listed):
        refs = [_ref(1, listed, year=2020, title="A")]
        assert self._resolve(refs, f"({cited}, 2020)")[0][2] == ()

    def test_initials_reach_a_body_of_any_kind(self):
        refs = [
            _ref(1, "World Health Organization", year=2020, title="A"),
            _ref(2, "National Institute of Mental Health", year=2020, title="B"),
            _ref(3, "Okafor, C.", year=2020, title="C"),
        ]
        out = self._resolve(refs, "(WHO, 2020)", "(NIMH, 2020)")
        assert [bib_ids for _t, _c, bib_ids in out] == [(1,), (2,)]

    def test_the_entry_prints_the_short_form_of_its_organisation(self):
        refs = [
            _ref(1, "Nursing & Midwifery Council (NMC)", year=2018, title="A"),
            _ref(2, "Kultusministerkonferenz (KMK).", year=2018, title="B"),
            _ref(3, "Okafor, C. (Ed.)", year=2018, title="C"),
            _ref(4, "European Reef Authority (ERA), Lund K, Auer D", year=2018, title="D"),
        ]
        out = self._resolve(refs, "(NMC, 2018)", "KMK's (2018)", "Ed (2018)", "(ERA et al., 2018)")
        assert [bib_ids for _t, _c, bib_ids in out] == [(1,), (2,), (), (4,)]

    def test_initials_of_names_with_hyphens_and_in_other_languages(self):
        refs = [
            _ref(1, "Organisation for Economic Co-operation and Development", year=2025, title="A"),
            _ref(2, "Haute Autorité de Santé", year=2025, title="B"),
            _ref(3, "Instituto Nacional de Pesca", year=2025, title="C"),
        ]
        out = self._resolve(refs, "(OECD, 2025)", "(HAS, 2025)", "(INP, 2025)")
        assert [bib_ids for _t, _c, bib_ids in out] == [(1,), (2,), (3,)]

    def test_a_later_author_needs_the_name_as_cited(self):
        # "Freedman" is near "Friedman" and "John" opens "Johnson": neither is
        # the name of the second author.
        refs = [_ref(1, "Okafor, C., & Friedman, H.", year=2018, title="A")]
        assert self._resolve(refs, "Freedman (2018)")[0][2] == ()
        refs = [_ref(1, "Okafor, C., & Johnson, H.", year=2018, title="A")]
        assert self._resolve(refs, "John (2018)")[0][2] == ()

    def test_every_marker_in_a_group_names_the_work_read(self):
        refs = [
            _ref(1, "Smith, A.", year=2010, title="A"),
            _ref(2, "Jones, B.", year=2012, title="B"),
            _ref(3, "Lee, C.", year=2013, title="C"),
            _ref(4, "Kim, D.", year=2014, title="D"),
        ]
        text = "(Smith, 2010, cited in Jones, 2012; Lee, 2013, cited in Kim, 2014)"
        assert self._resolve(refs, text)[0][2] == (2, 4)

    def test_a_citation_without_a_marker_beside_one_that_has_it_is_read_whole(self):
        refs = [
            _ref(1, "Smith, A.", year=2010, title="A"),
            _ref(2, "Jones, B.", year=2012, title="B"),
            _ref(3, "Lee, C.", year=2013, title="C"),
        ]
        text = "(Lee, 2013; Smith, 2010, cited in Jones, 2012)"
        assert self._resolve(refs, text)[0][2] == (2, 3)

    def test_a_marker_followed_by_no_name_is_no_marker(self):
        refs = [_ref(1, "Smith, A.", year=2010, title="A"), _ref(2, "Jones, B.", year=2012)]
        text = "Smith (2010) is cited in many papers (Jones, 2012)."
        assert self._resolve(refs, text)[0][2] == (1, 2)

    def test_a_marker_followed_by_a_name_without_a_year_leaves_the_work_before_it(self):
        refs = [_ref(1, "Smith, A.", year=2010, title="A"), _ref(2, "Jones, B.", year=2012)]
        assert self._resolve(refs, "(Smith, 2010, as cited in Jones)")[0][2] == (1,)

    def test_cited_by_is_no_marker_and_leaves_the_work_before_it(self):
        refs = [_ref(1, "Smith, A.", year=2010, title="A"), _ref(2, "Jones, B.", year=2012)]
        assert self._resolve(refs, "(Smith, 2010, cited by Jones, 2012)")[0][2] == (1,)

    def test_unknown_citation_links_nothing(self):
        refs = [_ref(1, "Okafor, C.", year=2018, title="A")]
        assert self._resolve(refs, "Sato (2018)", "Okafor (2012)")[0][2] == ()
        assert self._resolve(refs, "Sato (2018)", "Okafor (2012)")[1][2] == ()

    def test_same_family_same_year_without_other_evidence_links_nothing(self):
        refs = [
            _ref(1, "Okafor, C.", year=2018, title="A"),
            _ref(2, "Okafor, C.", year=2018, title="B"),
        ]
        assert self._resolve(refs, "Okafor (2018)")[0][2] == ()

    def test_no_references_and_no_citations(self):
        assert self._resolve([], "Okafor (2018)") == [(10, "Okafor (2018)", ())]
        assert self._resolve([_ref(1, "Okafor, C.", year=2018)]) == []


class TestPrintedForms:
    """Ways in which papers print a citation that name its work beyond doubt."""

    REFS = [
        _ref(1, "Zeni, S., Laudanna, I., & Hein, E.", year=2020, title="Eyes"),
        _ref(2, "Vorms, M., & Hahn, U.", year=2022, title="Truth"),
        _ref(3, "Corina, D., & Singleton, J.", year=2009, title="Signs"),
    ]

    @pytest.mark.parametrize("rules", [False, True])
    @pytest.mark.parametrize(
        ("text", "bib_id"),
        [
            ("Zeni et al., (2020) used natural scenes.", 1),
            ("As in Zeni, et al., (2020) and others.", 1),
            ("According to Corina & Singleton, (2009) children look away.", 3),
            ("In a study by Vorms and colleagues (2022), it did.", 2),
            ("Vorms and co-workers (2022) found it.", 2),
            ("We took Zeni et al.’s (2020) scenes.", 1),
            ("We took Zeni et al's (2020) scenes.", 1),
            ("This agrees with Zeni et al.'s results (2020) in part.", 1),
            ("This agrees with Zeni et al.'s findings (2020) in part.", 1),
            ("It was not so in Corina and Singleton’ study (2009).", 3),
        ],
    )
    def test_names_before_a_year_in_parentheses(self, text, bib_id, rules):
        xrefs = detect_author_year_xrefs([_sent(1, text)], self.REFS, rules=rules)
        assert [x.xref_id for x in xrefs] == [bib_id]

    def test_a_year_that_follows_a_semicolon_belongs_to_the_names_before_it(self):
        refs = [
            _ref(1, "Batterink, L., Reber, P., & Paller, K.", year=2015, year_suffix="a"),
            _ref(2, "Batterink, L., Reber, P., & Paller, K.", year=2015, year_suffix="b"),
            _ref(3, "Batterink, L., & Paller, K.", year=2017),
            _ref(4, "Batterink, L., & Paller, K.", year=2019),
            _ref(5, "Meeks, J.", year=2011),
        ]
        text = "Learners know it (Batterink et al., 2015a; 2015b; 2017, 2019; Meeks, 2011)."
        _x, _a, candidates = match_with_candidates([_sent(1, text)], refs)
        linked = [c for c in candidates if c.accepted]
        assert [(c.raw, c.bib_ids) for c in linked] == [
            ("Batterink et al., 2015a", (1,)),
            ("2015b", (2,)),
            ("2017, 2019", (3,)),
            ("2017, 2019", (4,)),
            ("Meeks, 2011", (5,)),
        ]
        assert all(text[c.start : c.end] == c.raw for c in linked)

    def test_a_year_after_a_body_without_one_is_not_the_author_s_before_it(self):
        refs = [_ref(1, "Jones, A.", year=2008), _ref(2, "Jones, A.", year=2011)]
        text = "It is common (Jones, 2008; Office for National Statistics; 2011)."
        assert [x.xref_id for x in detect_author_year_xrefs([_sent(1, text)], refs)] == [1]

    def test_a_number_after_a_semicolon_is_no_year_of_the_names_before_it(self):
        refs = [_ref(1, "Meeks, J.", year=2011), _ref(2, "Meeks, J.", year=2024)]
        text = "It was approved (Meeks, 2011; 2024-74) by the board."
        assert [x.xref_id for x in detect_author_year_xrefs([_sent(1, text)], refs)] == [1]

    def test_an_abbreviation_in_parentheses_does_not_hide_the_group(self):
        refs = [
            _ref(1, "Czajkowski, S., Powell, L., & Adler, N.", year=2015),
            _ref(2, "Ministry of Health and Child Care (Zimbabwe)", year=2020),
        ]
        sents = [
            _sent(1, "A trial (see The Behavioral Trials (ORBIT) model; Czajkowski et al., 2015)."),
            _sent(2, "The burden fell (Ministry of Health & Child Care (Zimbabwe), 2020)."),
        ]
        assert [(x.text_id, x.xref_id) for x in _rule_xrefs(sents, refs)] == [(1, 1), (2, 2)]

    @pytest.mark.parametrize(
        ("text", "bib_ids"),
        [
            ("(Smith & Lee, 2008, for a recent discussion see Clevinger & Mace, 2024)", [1, 2]),
            ("(Conti, 2021, in Clevinger & Mace, 2024)", [2]),
            ("Smith and Lee (2008, as cited in Clevinger & Mace, 2024) say so.", [1, 2]),
        ],
    )
    def test_a_work_named_after_see_or_in_has_its_own_names(self, text, bib_ids):
        refs = [
            _ref(1, "Smith, A., & Lee, B.", year=2008),
            _ref(2, "Clevinger, A., & Mace, J.", year=2024),
            # The year of the second work is not another year of the first.
            _ref(3, "Smith, A., & Lee, B.", year=2024),
            _ref(4, "Conti, P.", year=2024),
        ]
        xrefs = detect_author_year_xrefs([_sent(1, text)], refs)
        assert sorted(x.xref_id for x in xrefs) == bib_ids

    def test_a_reprint_names_the_edition_listed(self):
        refs = [_ref(1, "Arnheim, R.", year=2004)]
        text = "According to Arnheim (1954/2004) a good work is in balance."
        assert [x.xref_id for x in detect_author_year_xrefs([_sent(1, text)], refs)] == [1]

    def test_an_edited_book_is_cited_by_its_editors(self):
        refs = [_ref(1, None, year=2008, editors="Granger, S., & Meunier, F.")]
        text = "This is phraseology (Granger & Meunier, 2008)."
        assert [x.xref_id for x in detect_author_year_xrefs([_sent(1, text)], refs)] == [1]

    def test_the_leading_authors_named_tell_two_works_of_a_year_apart(self):
        refs = [
            _ref(1, "Burlaka, V., Burlaka, J., Klochkov, V., Bryant, J., & Parker, S.", year=2026),
            _ref(
                2,
                "Burlaka, V., Klochkov, V., Serdyuk, O., Tadese, H., Kohli, H., & Hong, J.",
                year=2026,
            ),
        ]
        text = "Stress is high (Burlaka, Burlaka, et al., 2026; Burlaka, Klochkov, et al., 2026)."
        assert [x.xref_id for x in detect_author_year_xrefs([_sent(1, text)], refs)] == [1, 2]

    def test_a_word_before_the_names_holds_no_place_among_the_authors(self):
        refs = [
            _ref(1, "Lee, A., & Park, B.", year=2010),
            _ref(2, "Park, B., & Lee, A.", year=2010),
        ]
        text = "It was built before (Model by Lee & Park, 2010)."
        assert [x.xref_id for x in detect_author_year_xrefs([_sent(1, text)], refs)] == [1]

    def test_a_work_cut_by_a_column_break_is_linked_where_its_year_stands(self):
        refs = [
            _ref(1, "Graziano, M., & Cooke, D.", year=2006),
            _ref(2, "Rizzolatti, G.", year=1997),
            _ref(3, "Fogassi, L.", year=1996),
            _ref(4, "Cooke, D.", year=2006),
        ]
        sents = [
            _sent(1, "It has a neural basis (Rizzolatti, 1997; Graziano and"),
            _sent(2, "Cooke 2006; Fogassi, 1996). It is plastic."),
        ]
        _x, _a, candidates = match_with_candidates(sents, refs)
        assert [(c.text_id, c.raw, c.bib_ids) for c in candidates if c.accepted] == [
            (1, "Rizzolatti, 1997", (2,)),
            (2, "Cooke 2006", (1,)),
            (2, "Fogassi, 1996", (3,)),
        ]

    def test_initials_end_a_name_where_the_comma_is_lost(self):
        assert extract_families("Lohmann J Butz MV") == ["Lohmann", "Butz"]
        assert extract_families("Sarrut D Etxebeste A Muñoz E") == ["Sarrut", "Etxebeste", "Muñoz"]
        # One author: a name in capitals, and a generation after the initials.
        assert extract_families("DE SOUZA AB", rules=True) == ["DE SOUZA"]
        assert extract_families("Burdsall HH Jr") == ["Burdsall HH Jr"]

    def test_dotless_middle_initial_in_given_first_byline_is_not_split_as_vancouver(self):
        assert extract_families("Alice B Carter and Carl Davis", rules=True) == [
            "Alice B Carter",
            "Carl Davis",
        ]
        assert extract_families("Alice B Carter, Carl D Davis, and Emma Green", rules=True) == [
            "Alice B Carter",
            "Carl D Davis",
            "Emma Green",
        ]
        refs = [_ref(1, "Alice B Carter and Carl Davis", year=2018)]
        assert [
            x.xref_id for x in _rule_xrefs([_sent(1, "Prior work (Carter and Davis, 2018).")], refs)
        ] == [1]

    def test_title_cased_surname_matching_particle_spelling_links(self):
        refs = [
            _ref(1, "Wei Du and Alan Ray", year=2017),
            _ref(2, "Minh Le, Sara Kim, and Paul Cho", year=2019),
            _ref(3, "Berg van", year=2017),
        ]
        assert [
            x.xref_id
            for x in _rule_xrefs(
                [_sent(1, "See (Du and Ray, 2017) and (Le et al., 2019), not (Van, 2017).")],
                refs,
            )
        ] == [1, 2]

    def test_same_year_organisation_tie_is_ambiguous_not_unmatched(self):
        refs = [
            _ref(1, "North Valley Council [NVC].", year=2025, title="Annual Staff Directory"),
            _ref(2, "North Valley Council [NVC].", year=2025, title="Annual Budget Review"),
        ]
        xrefs, ambiguous, candidates = match_with_candidates(
            [_sent(1, "Figures come from (North Valley Council [NVC], 2025).")],
            refs,
            rules=True,
        )
        assert xrefs == []
        assert len(ambiguous) == 1
        assert sorted(ambiguous[0].candidate_bib_ids) == [1, 2]
        assert [c.rejection_reasons for c in candidates] == [("ambiguous_same_surname_year",)]

    def test_report_cited_by_title_links_to_reference_with_org_author(self):
        refs = [
            _ref(
                1,
                "Energy Planning Unit",
                year=2021,
                title="National Energy Transition Blueprint. Energy Planning Unit",
            )
        ]
        assert [
            x.xref_id
            for x in _rule_xrefs(
                [_sent(1, "Targets follow (National Energy Transition Blueprint, 2021).")],
                refs,
            )
        ] == [1]


class TestGroupAuthors:
    """A body, or a title in the author's place, is cited by its whole name."""

    REFS = [
        _ref(1, "American Diabetes Association", year=None, title="Signs"),
        _ref(2, "American Diabetes Association Professional Practice Committee", year=2024),
        _ref(3, "The jamovi project", year=2020, title="jamovi"),
        _ref(4, None, year=2020, title="The Physical Activity Readiness Questionnaire"),
        _ref(5, "Health Service", year=2019, title="A"),
        _ref(6, "HSE", year=None, title="Hypos"),
        _ref(7, None, year=None, title="Samples"),
    ]

    @pytest.mark.parametrize(
        ("text", "bib_id"),
        [
            ("(American Diabetes Association, n.d.)", 1),
            ("(American Diabetes Association, n.d., para. 2)", 1),
            ("(jamovi project, 2020)", 3),
            ("(see The jamovi project, 2020)", 3),
            ("(a module of The jamovi project, 2020)", 3),
            ("(‘The Physical Activity Readiness Questionnaire’, 2020)", 4),
            ("(Health Service Executive (HSE), n.d.)", 6),
        ],
    )
    def test_the_whole_name_links(self, text, bib_id):
        assert [x.xref_id for x in _rule_xrefs([_sent(1, text)], self.REFS)] == [bib_id]

    @pytest.mark.parametrize(
        "text",
        [
            "(National Health Service Board, 2019)",
            "(American Diabetes Association, 2023)",
            "(Diabetes Association, n.d.)",
            "(n.d., not detected in Health samples)",
            "(data on Samples, n.d.)",
        ],
    )
    def test_part_of_a_name_or_another_year_links_nothing(self, text):
        assert _rule_xrefs([_sent(1, text)], self.REFS) == []

    @pytest.mark.parametrize(
        ("text", "bib_ids"),
        [
            ("(World Health Organization, 2018, n.d.)", [1]),
            ("(Prince, 2010, and World Health Organization, n.d.)", [3]),
            ("(Prince, 2010, Jones, n.d.)", [3]),
        ],
    )
    def test_a_work_without_a_year_leaves_the_dated_ones_before_it(self, text, bib_ids):
        refs = [
            _ref(1, "World Health Organization", year=2018),
            _ref(2, "World Health Organization", year=None),
            _ref(3, "Prince, M.", year=2010),
        ]
        assert sorted(x.xref_id for x in _rule_xrefs([_sent(1, text)], refs)) == bib_ids

    @pytest.mark.parametrize(
        ("text", "bib_ids"),
        [
            # The last of several authors, and the end of a longer name.
            ("(Prince & World Health Organization, 2019)", [2]),
            ("(Prince, World Health Organization, 2019)", [2]),
            ("(Prince & The World Health Organization, 2019)", [2]),
            ("(NSW Department of Health, 2019)", []),
            ("(Institute for Public Health, 2019)", []),
            # Words that open the citation are no part of the name.
            ("(See World Health Organization, 2019)", [1]),
            ("According to the World Health Organization (2019), it is.", [1]),
            ("The Department of Health (2019) says so.", [3]),
        ],
    )
    def test_a_name_that_goes_on_is_another_one(self, text, bib_ids):
        refs = [
            _ref(1, "World Health Organization", year=2019),
            _ref(2, "Prince, M., & World Health Organization", year=2019),
            _ref(3, "Department of Health", year=2019),
            _ref(4, "New South Wales Department of Health", year=2019),
            _ref(5, "Public Health", year=2019),
        ]
        assert [x.xref_id for x in _rule_xrefs([_sent(1, text)], refs)] == bib_ids

    @pytest.mark.parametrize(
        ("cite", "authors"),
        [
            ("(SAMHSA, 2014)", "Substance Abuse and Mental Health Services Administration"),
            ("NASEM (2014)", "National Academies of Sciences, Engineering, and Medicine"),
            (
                "(WHO & UNHCR, 2014)",
                "World Health Organization, & United Nations High Commissioner for Refugees",
            ),
        ],
    )
    def test_initials_of_a_name_with_and_or_of_two_bodies(self, cite, authors):
        from bibr.structure.citation_matcher import resolve_citations_by_rules

        refs = [_ref(1, authors, year=2014), _ref(2, "Wang, H., and Ou, N.", year=2014)]
        assert resolve_citations_by_rules([(1, cite)], refs)[0][2] == (1,)

    def test_initials_of_several_people_are_no_body(self):
        from bibr.structure.citation_matcher import resolve_citations_by_rules

        refs = [_ref(1, "Wang H and Ou N", year=2014)]
        assert resolve_citations_by_rules([(1, "(WHO, 2014)")], refs)[0][2] == ()


@pytest.mark.parametrize(
    ("authors", "text", "cited"),
    [
        # BibTeX from Google Scholar writes "Chromý" so.
        (
            "Chromỳ, J., & Brand, J. L.",
            "It holds in Czech (Chromỳ & Brand, 2020).",
            "(Chromỳ & Brand, 2020)",
        ),
        (
            "Nguyễn, T. H., Trần, V., & Lê, A.",
            "It holds, as Nguyễn et al. (2020) show.",
            "Nguyễn et al. (2020)",
        ),
        ("Ṣerban, A.", "It was seen (Ṣerban, 2020).", "(Ṣerban, 2020)"),
    ],
)
def test_a_name_with_a_letter_of_latin_extended_additional_is_linked(authors, text, cited):
    xrefs = _rule_xrefs([_sent(1, text)], [_ref(7, authors)])
    assert [(x.xref_id, x.contents) for x in xrefs] == [(7, cited)]

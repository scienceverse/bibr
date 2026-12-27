import pytest

from bibr.extract import merge_split
from bibr.extract.merge_split import find_interior_onsets, split_merged_refs

# --- merged segments that MUST split (one onset each) ---
P_PERSONAL = (
    "Kahneman, D., & Tversky, A. (1982). The psychology of preferences. "
    "Scientific American, 246, 160-173. Kühberger, A. (1998). The influence of "
    "framing on risky decisions: A meta-analysis. Organizational Behavior and "
    "Human Decision Processes, 75, 23-55."
)
P_CORP_TERM = (
    "Shah, A., Mullainathan, S., & Shafir, E. (2012). Some consequences of having "
    "too little. Science, 338, 682-685. Social and Behavioral Sciences Team. (2015). "
    "Social and behavioral sciences team annual report. Executive Office of the President."
)
P_PERSONAL2 = (
    "Sugita, Y., & Suzuki, Y. (2003). Implicit estimation of sound-arrival time. "
    "Nature, 421, 911. Summerfield, C., & de Lange, F. P. (2014). Expectation in "
    "perceptual decision making. Nature Reviews Neuroscience, 15, 745-756."
)
P_URL_NDOT = (
    "Servick, K. (2017). GM banana shows promise against deadly fungus strain. "
    "Science. https://www.sciencemag.org/news/2017/11/gm-banana-shows-promise-"
    "against-deadly-fungus-strain United Nations. (n.d.). Global issues: Food. "
    "https://www.un.org/en/global-issues/food"
)
P_DIACRITIC = (
    "Bruce, V., & Young, A. (1986). Understanding face recognition. British Journal "
    "of Psychology, 77, 305-327. Bürkner, P.-C. (2017). brms: An R package for "
    "Bayesian multilevel models using Stan. Journal of Statistical Software, 80, 1-28."
)
P_CORP2 = (
    "U.S. Office of Management and Budget. (2010). 2010 standards for delineating "
    "metropolitan and micropolitan statistical areas. Federal Register, 75, 37246-37252. "
    "U.S. Social Security Administration. (2023). Top 10 baby names. "
    "https://www.ssa.gov/oact/babynames/"
)
MERGED = [P_PERSONAL, P_CORP_TERM, P_PERSONAL2, P_URL_NDOT, P_DIACRITIC, P_CORP2]

# --- genuine single references that MUST NOT split ---
N_ORIG_WORK = (
    "Freud, S. (1953). The interpretation of dreams (J. Strachey, Trans.). "
    "Basic Books. (Original work published 1900)."
)
N_REPRINT = (
    "Watson, J. B. (1994). Psychology as the behaviorist views it. Psychological "
    "Review, 101, 248-253. (Reprinted from Psychological Review, 1913, 20, 158-177)"
)
N_EDITION = (
    "American Psychological Association. (2020). Publication manual of the American "
    "Psychological Association (7th ed.). Author."
)
N_TITLE_YEAR = (
    "Reinhart, C. M., & Rogoff, K. S. (2009). Lessons from the 2008 financial "
    "crisis. American Economic Review, 99, 466-472."
)
N_CLEAN_SINGLE = (
    "Tversky, A., & Kahneman, D. (1981). The framing of decisions and the "
    "psychology of choice. Science, 211, 453-458."
)
# two bare anchors but a meta-word in between → must NOT split
N_META_BARE = (
    "Skinner, B. F. (1948). Superstition in the pigeon. Journal of Experimental "
    "Psychology, 38, 168-172. Reprinted in Cumulative Record (1992)."
)
# two bare anchors but the second is preceded by lowercase prose → must NOT split
N_PROSE = (
    "Author, A. (2019). A study of outcomes measured in 2010 versus baseline "
    "collected earlier (2005)."
)
SINGLES = [
    N_ORIG_WORK,
    N_REPRINT,
    N_EDITION,
    N_TITLE_YEAR,
    N_CLEAN_SINGLE,
    N_META_BARE,
    N_PROSE,
]


N_INTITLE_CORRECTION = (
    "Morey, R. D. (2008). Confidence intervals from normalized data: A correction "
    "to Cousineau (2005). Tutorials in Quantitative Methods for Psychology, 4, 61-64."
)
N_INTITLE_COMMENT = (
    "Wagenmakers, E.-J., Wetzels, R., Borsboom, D., & van der Maas, H. L. J. (2011). "
    "Why psychologists must change the way they analyze their data: The case of psi: "
    "Comment on Bem (2011). Journal of Personality and Social Psychology, 105, 426-432."
)
N_INTITLE_REPLY = (
    "Levine, L. J., Lench, H. C., Kaplan, R. L., & Safer, M. A. (2013). Like "
    "Schrodinger's cat, the impact bias is both dead and alive: Reply to Wilson and "
    "Gilbert (2013). Journal of Personality and Social Psychology, 105, 74-84."
)
N_INTITLE_COMMENT_ON = (
    "Rothstein, J. (2007). Does competition among public schools benefit students "
    "and taxpayers? A comment on Hoxby (2000). American Economic Review, 97, 2026-2037."
)
INTITLE_SINGLES = [
    N_INTITLE_CORRECTION,
    N_INTITLE_COMMENT,
    N_INTITLE_REPLY,
    N_INTITLE_COMMENT_ON,
]

# --- REAL merges whose ref1 TITLE contains a citation verb far from the 2nd date ---
# The guard must NOT suppress these (substring "responses"/"Corrections"/"A comment.").
M_VERB_RESPONSES = (
    "Spence, K. W., & Ross, L. E. (1959). A methodological study of the form and "
    "latency of eyelid responses. Journal of Experimental Psychology, 58, 376-381. "
    "Squire, L. R. (1994). Declarative and nondeclarative memory. Journal of "
    "Cognitive Neuroscience, 4, 232-243."
)
M_VERB_CORRECTIONS = (
    "Hautus, M. J. (1995). Corrections for extreme proportions and their biasing "
    "effects on estimated values of d-prime. Behavior Research Methods, 27, 46-51. "
    "Holmes, E. (2018). Mental imagery in emotion. Clinical Psychology Review, 60, 1-10."
)
M_VERB_COMMENT_TITLE = (
    "Fachin, S. (2004). Bootstrap inference on cointegrating coefficients: A comment. "
    "Economics Bulletin, 3, 1-8. Fachin, S. (2007). Long-run trends in the dynamics "
    "of expenditure. Empirical Economics, 33, 19-35."
)
MERGED_WITH_VERB_IN_TITLE = [M_VERB_RESPONSES, M_VERB_CORRECTIONS, M_VERB_COMMENT_TITLE]


# --- NUMBERED (Vancouver/Nature/IEEE) merges: year-at-END, "N." delimiter ---
# These defeat the author-date heuristic (no author lead before the 2nd date),
# but the sequential "N." markers are an unambiguous boundary. MUST split.
P_NUM_EYECOLOR = (
    "1. Zietsch, B. P., Verweij, K. J. H. & Martin, N. G. Variation in human mate "
    "choice. The American Naturalist 177, 605-616 (2011). "
    "2. Nojo, S., Tamura, S. & Ihara, Y. Human homogamy in facial characteristics. "
    "Human Nature 23, 323-334 (2012). "
    "3. Rantala, M. J. & Marcinkowska, U. M. The role of sexual imprinting. "
    "Behavioral Ecology and Sociobiology 65, 859-873 (2011)."
)
# geom-style merge starting mid-list (6,7,8); ref 7 author "ten Cate" is lowercase
P_NUM_MIDLIST = (
    "6. Bateson, P. Preferences for cousins in Japanese quail. Nature 295, 236-237 (1982). "
    "7. ten Cate, C. & Vos, D. R. Sexual Imprinting and Evolutionary Processes in Birds. "
    "Advances in the Study of Behavior 28, 1-31 (1999). "
    "8. Bereczkei, T., Gyuris, P. & Bernath, L. Homogamy, genetic similarity, and "
    "imprinting. Personality and Individual Differences 33, 677-690 (2002)."
)
NUMBERED_MERGED = [P_NUM_EYECOLOR, P_NUM_MIDLIST]

# --- single NUMBERED references that MUST NOT split (precision) ---
N_NUM_SINGLE = (
    "1. Burley, N. T. The meaning of assortative mating. Ethology and Sociobiology "
    "4, 191-203 (1983)."
)
N_NUM_VOL = (  # interior "Vol. 2." is a volume marker, not a reference onset
    "1. Burnham, K. P. & Anderson, D. R. Model selection and multimodel inference, "
    "Vol. 2. Springer (2002)."
)
N_NUM_EDITION = (  # "Edition 2." mid-reference, not preceded by a ref-ending boundary
    "1. American Psychological Association. Publication manual. Edition 2. Washington, DC (2020)."
)
NUMBERED_SINGLES = [N_NUM_SINGLE, N_NUM_VOL, N_NUM_EDITION]

NUMBERED_VANCOUVER_SINGLES = [
    (
        "1. Blair RJR. The neurobiology of psychopathic traits in youths. "
        "Nat Rev Neurosci. 2013. https://doi.org/10.1038/nrn3577."
    ),
    (
        "2. Dekkers TJ, Popma A, van Rentergem JAA, Bexkens A, Huizenga HM. "
        "Risky decision-making in attention-deficit/hyperactivity disorder. "
        "Clin Psychol Rev. 2016. https://doi.org/10.1016/j.cpr.2016.03.001."
    ),
    "in cocaine-dependent individuals. Addict Biol. 2015. https://doi.org/10.1111/adb.12143.",
    (
        "3. Rotge JY, Poitou C, Fossati P, Aron-Wisnewsky J, Oppert JM. "
        "Decision-making in obesity without eating disorders. "
        "Obes Rev. 2017. https://doi.org/10.1111/obr.12549."
    ),
]


# --- BARE-YEAR (arXiv/ACL) merges: "FirstName LastName, ... YEAR. Title." ---
# No numbered marker and no parenthesized date, so both other detectors are
# blind; the "<byline>. YEAR. <title>" shape is the only signal. These are the
# geom under-segmentation failures (BERT refs merged into one bib record). The
# strings are the real OCR reference-content blocks from arxiv_bert.json.
P_BAREYEAR_BERT = (
    "Rami Al-Rfou, Dokook Choe, Noah Constant, Mandy Guo, and Llion Jones. 2018. "
    "Character-level language modeling with deeper self-attention. arXiv preprint "
    "arXiv:1808.04444. Rie Kubota Ando and Tong Zhang. 2005. A framework for learning "
    "predictive structures from multiple tasks and unlabeled data. Journal of Machine "
    "Learning Research, 6(Nov):1817–1853. Luisa Bentivogli, Bernardo Magnini, Ido "
    "Dagan, Hoa Trang Dang, and Danilo Giampiccolo. 2009. The fifth PASCAL recognizing "
    "textual entailment challenge. In TAC. NIST."
)
# dense-comma "Lastname, Firstname and Lastname, Firstname." byline style
P_BAREYEAR_DENSE = (
    "Bengio, Yoshua and Glorot, Xavier. 2010. Understanding the difficulty of training "
    "deep feedforward neural networks. In Proceedings of AISTATS, pages 249-256. "
    "LeCun, Yann and Bengio, Yoshua. 1995. Convolutional networks for images, speech, "
    "and time series. The handbook of brain theory and neural networks, 3361."
)

# --- single BARE-YEAR references that MUST NOT split (precision) ---
# title itself contains a year ("the 2019 shared task") — not a byline onset
N_BAREYEAR_TITLE_YEAR = (
    "Rie Kubota Ando and Tong Zhang. 2005. A framework for the 2019 shared task. JMLR."
)
# single APA "(2019)" ref — parenthesized, not the bare shape
N_BAREYEAR_APA = "Smith, J. (2019). The title of the paper. Journal of Psychology, 12, 45-60."
# prose "In 2018. " after a real ref — "2018" opens no author byline
N_BAREYEAR_PROSE = (
    "Smith, John. 2005. A retrospective study. In 2018. The field changed dramatically."
)
# single ACL ref with initials — "K. Toutanova. 2019." is one byline, not a merge
N_BAREYEAR_INITIALS = (
    "J. Devlin, M. Chang, K. Lee, and K. Toutanova. 2019. BERT pretraining. NAACL."
)
BAREYEAR_SINGLES = [
    N_BAREYEAR_TITLE_YEAR,
    N_BAREYEAR_APA,
    N_BAREYEAR_PROSE,
    N_BAREYEAR_INITIALS,
]


def test_bareyear_merge_yields_two_interior_onsets():
    onsets = find_interior_onsets(P_BAREYEAR_BERT)
    assert len(onsets) >= 2, f"expected >=2 onsets, got {onsets}"
    assert P_BAREYEAR_BERT[onsets[0] :].startswith("Rie Kubota Ando")
    assert P_BAREYEAR_BERT[onsets[1] :].startswith("Luisa Bentivogli")


def test_bareyear_merge_splits_into_three():
    out, n_new = split_merged_refs([P_BAREYEAR_BERT])
    assert n_new == 2, f"expected +2, got +{n_new}: {out}"
    assert out[0].startswith("Rami Al-Rfou")
    assert out[1].startswith("Rie Kubota Ando")
    assert out[2].startswith("Luisa Bentivogli")


def test_bareyear_dense_comma_byline_splits():
    onsets = find_interior_onsets(P_BAREYEAR_DENSE)
    assert len(onsets) == 1, f"expected 1 onset, got {onsets}"
    assert P_BAREYEAR_DENSE[onsets[0] :].startswith("LeCun, Yann and Bengio, Yoshua")


def test_bareyear_singles_do_not_split():
    for s in BAREYEAR_SINGLES:
        assert find_interior_onsets(s) == [], f"false split on bare-year single: {s[:60]}..."


@pytest.mark.parametrize("initials", ["M.-A.", "J.-P.", "J.R.", "M.\u2010A.", "K."])
def test_bareyear_compound_initials_stay_inside_the_byline(initials):
    """ "... and M.-A. Family. 2005." is the last author of one byline, not a new entry."""
    single = (
        f"Richards, F., S. Miller, M. Garner, and {initials} Sellers. 2005. "
        "\u201cDiversity of fungi retrieved from an old-growth forest.\u201d "
        "New Botanist 166, no. 3: 1011\u20131023."
    )
    assert find_interior_onsets(single) == []
    assert split_merged_refs([single]) == ([single], 0)


def test_bareyear_merge_after_a_page_range_still_splits():
    """The initials guard reads the token before the byline, not any short token."""
    merged = (
        "Richards, F., S. Miller, and M.-A. Sellers. 2005. Diversity of fungi retrieved "
        "from an old-growth forest. New Botanist 166: 1011\u20131023. Rupert, Karl and "
        "Klein, Robert. 2019. Past and future perspectives of metabarcoding. Global "
        "Ecology 17: 547."
    )
    out, n_new = split_merged_refs([merged])
    assert n_new == 1
    assert out[0].endswith("1011\u20131023.")
    assert out[1].startswith("Rupert, Karl")


def test_initials_token():
    for token in ("K", "K.", "M.-A", "M.-A.", "J.R", "J-P", "H.-Y."):
        assert merge_split._is_initials_token(token), token
    for token in ("Sellers", "1011\u20131023", "Al", "166", "Chang", "e00547"):
        assert not merge_split._is_initials_token(token), token


def test_numbered_merge_splits_on_sequential_markers():
    onsets = find_interior_onsets(P_NUM_EYECOLOR)
    assert len(onsets) == 2, f"expected 2 onsets, got {onsets}"
    assert P_NUM_EYECOLOR[onsets[0] :].startswith("2. Nojo")
    assert P_NUM_EYECOLOR[onsets[1] :].startswith("3. Rantala")


def test_numbered_midlist_merge_splits_into_three():
    out, n_new = split_merged_refs([P_NUM_MIDLIST])
    assert n_new == 2, f"expected +2, got +{n_new}: {out}"
    assert out[0].startswith("6. Bateson")
    assert out[1].startswith("7. ten Cate")
    assert out[2].startswith("8. Bereczkei")


def test_numbered_singles_do_not_split():
    for s in NUMBERED_SINGLES:
        assert find_interior_onsets(s) == [], f"false split on numbered single: {s[:60]}..."


# Edition numbers printed before the edition word ("2. Aufl.") that happen to
# equal the next entry number.
NUMBERED_EDITION_BIBLIOGRAPHY = [
    "1. Müller A. Lehrbuch der Inneren Medizin. 2. Aufl. Stuttgart: Thieme; 2019.",
    "2. Schmidt B. Kardiologie. Berlin: Springer; 2018.",
    "3. Weber C. Pharmakologie. 4. Auflage. München: Elsevier; 2017.",
    "4. Meyer D. Chirurgie. Köln: Deutscher Ärzteverlag; 2016.",
    "5. Hansen E. Klinisk farmakologi. 6. udg. København: Munksgaard; 2015.",
    "6. Silva F. Farmacologia clínica. 7. ed. São Paulo: Atlas; 2014.",
]


def test_numbered_edition_markers_do_not_split():
    out, n_new = split_merged_refs(NUMBERED_EDITION_BIBLIOGRAPHY)

    assert out == NUMBERED_EDITION_BIBLIOGRAPHY
    assert n_new == 0


def test_numbered_merge_with_next_author_named_like_an_edition_word_still_splits():
    merged = (
        "1. Müller A. Lehrbuch. Stuttgart: Thieme; 2019. 2. Edwards J. Cardiology. Lancet; 2018."
    )

    out, n_new = split_merged_refs([merged])

    assert n_new == 1
    assert out == [
        "1. Müller A. Lehrbuch. Stuttgart: Thieme; 2019.",
        "2. Edwards J. Cardiology. Lancet; 2018.",
    ]


def test_numbered_bibliography_does_not_split_journal_year_tails():
    out, n_new = split_merged_refs(NUMBERED_VANCOUVER_SINGLES)

    assert out == NUMBERED_VANCOUVER_SINGLES
    assert n_new == 0


def test_numbered_bibliography_still_splits_sequential_numbered_merge():
    refs = [P_NUM_MIDLIST, N_NUM_SINGLE]

    out, n_new = split_merged_refs(refs)

    assert n_new == 2
    assert out[0].startswith("6. Bateson")
    assert out[1].startswith("7. ten Cate")
    assert out[2].startswith("8. Bereczkei")
    assert out[3] == N_NUM_SINGLE


def test_merge_split_keeps_surname_with_multi_initial_second_author():
    merged = (
        "Jennison, C., & Turnbull, B. W. (2000). Group sequential methods. "
        "Jones, L. V. (1952). Test of hypotheses."
    )

    split, added = split_merged_refs([merged])

    assert added == 1
    assert split == [
        "Jennison, C., & Turnbull, B. W. (2000). Group sequential methods.",
        "Jones, L. V. (1952). Test of hypotheses.",
    ]


def test_in_title_citation_single_does_not_split():
    # a single ref whose title cites "(Author Year)" must NOT be split
    for s in INTITLE_SINGLES:
        assert find_interior_onsets(s) == [], f"false split on in-title cite: {s[:70]}..."


# A Title Case title that opens right after the reference's own date and cites
# another work. Nothing separates the two dates, so there is no reference 1
# title between them and the second date cannot start a new reference.
N_INTITLE_TITLE_CASE = [
    (
        "Brown, T. (2018). Beyond Kahneman and Tversky (1979): Prospect Theory Today. "
        "Econ Review, 5, 1-20."
    ),
    "Jones, K. (2021). Why Smith (2019) was wrong. Journal of Things, 3, 4-5.",
    # eLife HTML reference list item (the authors carry no punctuation)
    (
        "Thomas DR Zumbo BD Kwan E Schweitzer L (2014) On Johnson's (2000) relative "
        "weights method for assessing variable importance: A reanalysis Multivariate "
        "Behavioral Research 49:329–338."
    ),
]


def test_title_case_in_title_citation_does_not_split():
    for s in N_INTITLE_TITLE_CASE:
        assert find_interior_onsets(s) == [], f"false split on in-title cite: {s[:70]}..."
    out, n_new = split_merged_refs(N_INTITLE_TITLE_CASE)
    assert out == N_INTITLE_TITLE_CASE
    assert n_new == 0


def test_merge_whose_second_title_cites_a_work_splits_once():
    merged = (
        "Adams, A. (2017). Loss aversion revisited. Econ Letters, 4, 1-9. "
        "Brown, T. (2018). Beyond Kahneman and Tversky (1979): Prospect Theory Today. "
        "Econ Review, 5, 1-20."
    )

    out, n_new = split_merged_refs([merged])

    assert n_new == 1
    assert out == [
        "Adams, A. (2017). Loss aversion revisited. Econ Letters, 4, 1-9.",
        "Brown, T. (2018). Beyond Kahneman and Tversky (1979): Prospect Theory Today. "
        "Econ Review, 5, 1-20.",
    ]


def test_merge_after_a_title_ending_in_a_date_still_splits():
    # Reference 1's title ends in its own parenthesized date, so the next
    # reference's lead follows a date with no letters in between. The title
    # guard measures from the date that opened reference 1, not that one.
    merged = (
        "Smith, J. (2001). Estimates of the population census (2000). "
        "Jones, K. (2002). Other title. Journal, 3, 1-5."
    )

    out, n_new = split_merged_refs([merged])

    assert n_new == 1
    assert out == [
        "Smith, J. (2001). Estimates of the population census (2000).",
        "Jones, K. (2002). Other title. Journal, 3, 1-5.",
    ]


def test_title_case_title_ending_in_a_date_splits_only_at_the_next_reference():
    # "Proceedings of the CHI Conference" reads as an author lead before its
    # "(2015)", but it opens right after reference 1's own date.
    merged = (
        "Lee, K. (2015). Proceedings of the CHI Conference (2015). "
        "Park, S. (2016). Interfaces. HCI, 2, 3-4."
    )

    out, n_new = split_merged_refs([merged])

    assert n_new == 1
    assert out == [
        "Lee, K. (2015). Proceedings of the CHI Conference (2015).",
        "Park, S. (2016). Interfaces. HCI, 2, 3-4.",
    ]


def test_real_merge_with_citation_verb_in_title_still_splits():
    # ref1's title legitimately contains reply/comment/correction -> must STILL split
    for s in MERGED_WITH_VERB_IN_TITLE:
        onsets = find_interior_onsets(s)
        assert len(onsets) == 1, f"lost a real split: {onsets} for {s[:70]}..."


def test_merged_segments_yield_one_onset():
    for s in MERGED:
        onsets = find_interior_onsets(s)
        assert len(onsets) == 1, f"expected 1 onset, got {onsets} for: {s[:60]}..."
        assert 0 < onsets[0] < len(s)


def test_onset_lands_at_the_second_reference_start():
    # the split point must begin the SECOND reference, prefix intact
    o = find_interior_onsets(P_CORP2)[0]
    assert P_CORP2[o:].startswith("U.S. Social Security Administration")
    o2 = find_interior_onsets(P_URL_NDOT)[0]
    assert P_URL_NDOT[o2:].startswith("United Nations")
    o3 = find_interior_onsets(P_PERSONAL)[0]
    assert P_PERSONAL[o3:].startswith("Kühberger")


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            "Fernández-López, M., & Gómez, P. (2021). Does letter rotation slow down word "
            "recognition? Psicológica, 42(1), 1–20. DOI: https://doi.org/10.20350/digitalCSIC/15259",
            "Perea, M., Marcet, A., Lozano, M., & Gomez, P. (2018). Is masked priming modulated "
            "by memory load? Memory and Cognition, 46, 1127–1135.",
        ),
        (
            "Keuleers, E., & Brysbaert, M. (2010). Wuggy: A multilingual pseudoword generator. "
            "Behavior Research Methods, 42. Doi: 10.3758/BRM.42.3.627",
            "Baayen, R. H., & Bates, D. (2008). Mixed-effects modeling with crossed random "
            "effects. Journal of Memory and Language, 59, 390–412.",
        ),
    ],
)
def test_a_link_stays_with_the_reference_it_closes(first, second):
    assert split_merged_refs([f"{first} {second}"]) == ([first, second], 1)


def test_single_references_yield_no_onset():
    for s in SINGLES:
        assert find_interior_onsets(s) == [], f"false split on: {s[:60]}..."


def test_split_separates_a_merged_pair():
    out, n_new = split_merged_refs([P_CORP2])
    assert n_new == 1
    assert len(out) == 2
    assert out[0].startswith("U.S. Office of Management and Budget")
    assert out[1].startswith("U.S. Social Security Administration")


def test_split_leaves_clean_singles_untouched():
    out, n_new = split_merged_refs(SINGLES)
    assert n_new == 0
    assert out == SINGLES


def test_split_is_one_sided_safe():
    mixed = [P_PERSONAL, N_CLEAN_SINGLE, P_CORP2, N_REPRINT]
    out, n_new = split_merged_refs(mixed)
    assert len(out) >= len(mixed)
    assert n_new == len(out) - len(mixed)


def test_split_is_best_effort_on_error(monkeypatch):
    def boom(_s):
        raise ValueError("synthetic")

    monkeypatch.setattr(merge_split, "find_interior_onsets", boom)
    out, n_new = split_merged_refs([P_CORP2, N_CLEAN_SINGLE])
    assert out == [P_CORP2, N_CLEAN_SINGLE]
    assert n_new == 0


# --- "[n]"-numbered (IEEE/ACM) lists ---
# The segmenter missed the start of "[11]": it sits at the continuation lines'
# x0 and the entry before it ends without a period.
P_BRACKET_MERGE = (
    "[10] Hu Z., Liu Q. Fast single image dehazing. In: Advances in Image and Graphics "
    "Technologies, Springer, Berlin, Heidelberg [11] R. Aishwarya, Yogitha. R, Kiruthiga. V, "
    "“Smart road surface monitoring with privacy preserved scene detection,” in Proc. "
    "ICOEI, 2020, pp. 1-5."
)


def test_bracket_numbered_merge_splits_at_the_next_marker():
    out, n_new = split_merged_refs([P_BRACKET_MERGE])

    assert n_new == 1
    assert out[0].endswith("Springer, Berlin, Heidelberg")
    assert out[1].startswith("[11] R. Aishwarya, Yogitha. R,")


def test_bracket_numbered_list_splits_only_on_the_next_number():
    # "[3]" and "[2019]" inside entry 7 are no markers of entry 8.
    single = (
        "[7] A. Author, “Revisiting the method of [3],” IEEE Trans. Ind. Electron., "
        "vol. 4, pp. 1-9, [2019] 2020."
    )
    out, n_new = split_merged_refs([single])

    assert out == [single]
    assert n_new == 0


@pytest.mark.parametrize(
    "single",
    [
        # a bracketed volume or note number before a dated parenthesis
        "[3] J. Doe, “Title,” Ann. Phys., vol. 12 [4] (2001), pp. 3-9.",
        "[9] S. Freud, Totem und Tabu [10] (1913).",
        # an in-text citation before a lowercase word outside Latin-1
        "[2] Иванов И.И. Комментарий к [3] работе о методах. М., 2001.",
        "[5] J. Nowak, Analiza [6] średnich wartości. Warszawa, 2010.",
    ],
)
def test_bracket_marker_inside_one_entry_does_not_split_it(single):
    out, n_new = split_merged_refs([single])

    assert out == [single]
    assert n_new == 0


def test_bracket_bibliography_keeps_single_entries():
    refs = [
        "[1] G. Caetano, Los retos de una nueva institucionalidad, 2004.",
        "[2] B. Author and C. Author, “A title [3] in brackets,” in Proc. X, 2010.",
        "[3] D. Author, “Another title,” J. Y, vol. 2, no. 3, 2011.",
    ]
    out, n_new = split_merged_refs(refs)

    assert out == refs
    assert n_new == 0


# --- a split must not duplicate an entry the segmenter already produced ---
# Overlapping regions carried the head of entry 34 into entry 33's segment;
# the full entry 34 follows as its own segment.
P_CARRIED_COPY = [
    (
        "[33] K.B. Chen, M. Novak, Sourcing under uncertainty, Manuf. Serv. Oper. Manag. "
        "12 (2) (2010) 226–254. [34] Z.G. Liu, T.D. Anderson and J.M. Cruz, Consumer "
        "environmental awareness and competition in two-stage supply chains, Eur."
    ),
    (
        "[34] Z.G. Liu, T.D. Anderson and J.M. Cruz, Consumer environmental awareness and "
        "competition in two-stage supply chains, Eur. J. Oper. Res. 218 (3) (2012) 602–613."
    ),
]


def test_split_drops_a_piece_that_repeats_a_listed_entry():
    out, n_new = split_merged_refs(P_CARRIED_COPY)

    assert out == [
        "[33] K.B. Chen, M. Novak, Sourcing under uncertainty, Manuf. Serv. Oper. Manag. "
        "12 (2) (2010) 226–254.",
        P_CARRIED_COPY[1],
    ]
    assert n_new == 0


def test_split_drops_a_dot_numbered_copy_of_a_listed_entry():
    refs = [
        "6. Bateson P. Mate choice. Cambridge University Press; 1983. 7. ten Cate C, Vos DR. "
        "Sexual imprinting and evolutionary",
        "7. ten Cate C, Vos DR. Sexual imprinting and evolutionary processes in birds. "
        "Adv Study Behav. 1999;28:1-31.",
    ]
    out, n_new = split_merged_refs(refs)

    assert out == ["6. Bateson P. Mate choice. Cambridge University Press; 1983.", refs[1]]
    assert n_new == 0


def test_split_keeps_an_entry_of_a_restarted_list_that_only_opens_like_another():
    # A second list restarts at [1]; its [2] opens like the first list's [2]
    # but is a different report.
    refs = [
        "[1] Doe J. Annual surveillance summary. 2019.",
        "[2] Centers for Disease Control and Prevention. Morbidity and Mortality Weekly "
        "Report 2016;65:1-3.",
        "[1] Smith J. Supplement list. 2020. [2] Centers for Disease Control and Prevention. "
        "Morbidity and Mortality Weekly Report 2021;70:9-12.",
    ]
    out, n_new = split_merged_refs(refs)

    assert out[-1] == (
        "[2] Centers for Disease Control and Prevention. Morbidity and Mortality Weekly "
        "Report 2021;70:9-12."
    )
    assert n_new == 1


def test_split_drops_a_carried_over_copy_that_turns_to_ocr_noise_after_its_opening():
    refs = [
        "4. Bell Y, Tessier A, Cachia C, Giroud M, Mossiat C, Bertrand N, Garnier P, Marie C. "
        "Time-dependent contribution of glial cells to BDNF production. Neurochem Int. "
        "2011;58:102-11.",
        "3. Lee TH, Kato H. Hypertension and BDNF. Brain Res. 2006;1101:1-9. 4. Bell Y, "
        "Tessier A, Cachia C, Giroud M, Mossiat C, Bertrand N, Garnier P, Marie C. "
        "Time-dependent contributlon of glial cells to BDNF",
    ]
    out, n_new = split_merged_refs(refs)

    assert out == [refs[0], "3. Lee TH, Kato H. Hypertension and BDNF. Brain Res. 2006;1101:1-9."]
    assert n_new == 0


def test_split_keeps_a_piece_whose_marker_is_listed_with_other_text():
    refs = [
        "6. Bateson P. Mate choice. Cambridge University Press; 1983. 7. ten Cate C, Vos DR. "
        "Sexual imprinting and evolutionary processes in birds. Adv Study Behav. 1999.",
        "7. Bereczkei T, Gyuris P. Sexual imprinting in human mate choice. Proc Biol Sci. 2004.",
    ]
    out, n_new = split_merged_refs(refs)

    assert n_new == 1
    assert out[1].startswith("7. ten Cate C")
    assert out[2] == refs[1]


from unittest.mock import Mock

from bibr.extract.ref_extractor import ReferenceExtractor
from bibr.paper_contents import PaperContents
from bibr.processing_warnings import WarningCode


def _bare_extractor():
    return ReferenceExtractor(Mock(spec=PaperContents), llm_client=Mock())


def test_maybe_split_noop_when_disabled():
    ext = _bare_extractor()
    ext._settings.REF_SPLIT_MERGED_REFS = False
    refs = [P_CORP2, N_CLEAN_SINGLE]
    assert ext._maybe_split_merged(refs) == refs


def test_maybe_split_splits_and_warns_when_enabled():
    ext = _bare_extractor()
    ext._settings.REF_SPLIT_MERGED_REFS = True
    out = ext._maybe_split_merged([P_CORP2, N_CLEAN_SINGLE])
    assert len(out) == 3
    warnings = ext.contents.processing_warnings
    assert any(w.code == WarningCode.REF_SEG_MERGE_SPLIT for w in warnings)


@pytest.mark.parametrize(
    "single",
    [
        # 1-word org/publisher/conference acronym before YEAR. <pages> or YEAR. <title>
        (
            "Vasimuddin M., Misra S., Li H.: Efficient architecture-aware acceleration of "
            "alignment kernels. 2019 International Parallel Symposium (IPDPS). IEEE. 2019. "
            "314–324. Publisher Full Text |"
        ),
        (
            "Kolar J., Novak P. 2020. Acoustic modeling for noisy speech. In Speech and "
            "Computer. SPECOM. 2020. Lecture Notes in Computer Science, vol. 12335."
        ),
        (
            "Red list report 2025: Conservation status of regional species. "
            "Nordic Institute of Ecology. 2026. Publisher Full Text |"
        ),
        (
            "Peterson, A.-C. Country ownership in climate finance. "
            "Policy Research Group. 2013. Also available on: https://example.org/report"
        ),
    ],
)
def test_bareyear_rejects_org_acronyms_and_non_title_tails(single):
    assert find_interior_onsets(single) == []
    assert split_merged_refs([single]) == ([single], 0)


@pytest.mark.parametrize(
    "single",
    [
        (
            "Ricker, T. J., Vergauwe, E., & Cowan, N. (2016). Decay theory of immediate "
            "memory: From Brown (1958) to today (2014). Quarterly Journal of Experimental "
            "Psychology, 69(10), 1969–1995."
        ),
        (
            "Adams, A. (2012). On the role of working memory. See Smith (2001) for an "
            "overview. Journal of Cognitive Studies, 14, 12–25."
        ),
        (
            "Baker, L. (2015). Historical perspectives on syntax. In Jones (2010), similar "
            "patterns are analyzed. Language Review, 8, 44–59."
        ),
    ],
)
def test_parendate_rejects_preposition_or_cue_leads(single):
    assert find_interior_onsets(single) == []


@pytest.mark.parametrize(
    "journal_part",
    [
        "Quarterly Journal of Experimental Psychology (2006), 74(6), 1021–1036.",
        "Quarterly Journal of Experimental Psychology (2006). 74(6), 1021–1036.",
        "Q J Exp Psychol (2006) 74:1021–1036.",
    ],
)
def test_a_journal_named_with_its_first_year_opens_no_entry(journal_part):
    # The catalogue name of a journal can hold the year it began. A title follows
    # the date of an entry; here the volume does.
    single = (
        "Bonmassar, C., & van Zoest, W. (2021). Eye movement patterns to social and "
        f"non-social cues in early deaf adults. {journal_part} "
        "https://doi.org/10.1177/1747021821998511"
    )
    assert split_merged_refs([single]) == ([single], 0)


@pytest.mark.parametrize(
    "second",
    [
        "Baker, M. (2016). 1,500 scientists lift the lid on reproducibility. Nature, 533, 452–454.",
        "Shah, A. (2019). 1,500-2,000 steps a day. Lancet, 3, 2–9.",
        "Orwell, G. (1949). 1984: A novel. Secker & Warburg.",
        "Orwell, G. (1949). 1984 (2nd ed.). Secker & Warburg.",
        "World Bank. (2019). 100,000 jobs for the young. World Bank.",
    ],
)
def test_an_entry_whose_title_opens_with_a_number_is_split_off(second):
    first = "Aarts, A. A. (2015). Estimating reproducibility. Science, 349(6251), aac4716."
    assert split_merged_refs([f"{first} {second}"]) == ([first, second], 1)


def test_the_articles_own_citation_is_no_entry_of_its_list():
    # The box with the article's own citation, read in the middle of the list.
    first = (
        "Rodd, J. M., Cai, Z. G., & Betts, H. N. (2016). The impact of recent and long-term "
        "experience on access to word meanings. Journal of Memory and Language, 87, 16–37. "
        "DOI: https://doi.org/10.1016/j.jml.2015.10.006 TO CITE THIS ARTICLE:"
    )
    own = (
        "Gilbert, R. A., & Rodd, J. M. (2022). Dominance Norms and Data for Spoken Ambiguous "
        "Words in British English. Journal of Cognition, 5(1): 4. "
        "DOI: https://doi.org/10.5334/joc.2019.194"
    )
    last = "Swinney, D. A. (1979). Lexical access. Journal of Verbal Behavior, 18(6), 645–659."

    assert split_merged_refs([f"{first} {own}"]) == ([first], 0)
    assert split_merged_refs([f"{first} {own} {last}"]) == ([first, last], 1)


@pytest.mark.parametrize(
    "own_and_next",
    [
        # An entry without a date in brackets is no onset and stays in the piece before it.
        "Gilbert, R. A. (2022). Dominance Norms. Journal of Cognition, 5(1): 4. "
        "R Core Team. R: A language for statistical computing. Vienna, 2022.",
        "Gilbert, R. A. (2022). Dominance Norms. Journal of Cognition, 5(1): 4. "
        "DOI: https://doi.org/10.5334/joc.194 R Core Team. R: A language. Vienna.",
    ],
)
def test_an_entry_read_together_with_the_articles_own_citation_is_kept(own_and_next):
    first = "Rodd, J. M. (2016). The impact. Memory, 87, 16–37. TO CITE THIS ARTICLE:"
    assert split_merged_refs([f"{first} {own_and_next}"]) == ([first, own_and_next], 1)


def test_an_entry_after_a_journal_named_with_its_first_year_is_split_off():
    first = (
        "Bonmassar, C. (2021). Eye movements in early deaf adults. Quarterly Journal of "
        "Experimental Psychology (2006), 74(6), 1021–1036."
    )
    second = "Bosworth, R. G. (2002). Spatial attention. Brain and Cognition, 49(1), 152–169."
    assert split_merged_refs([f"{first} {second}"]) == ([first, second], 1)


def test_parendate_allows_explicit_author_surname_matching_preposition():
    merged = (
        "Adams, A. (2010). First paper title. Journal A, 1, 1-5. "
        "See, K. (2001). Second paper title. Journal B, 2, 6-10."
    )
    out, n_new = split_merged_refs([merged])
    assert n_new == 1
    assert out[1].startswith("See, K. (2001)")


def test_split_drops_ocr_garbled_numbered_carryover_before_60_chars():
    refs = [
        (
            "[21] Rendle K., Abramson C. Designing qualitative research. BMJ Open. "
            "2019;9:e030123. [22] Malterud K., Siersma V., Guassora A. Sample size "
            "ilittiititdiidd bifti"
        ),
        (
            "[22] Malterud K., Siersma V., Guassora A. Sample size in qualitative "
            "interview studies: guided by information power. Qual Health Res. 2016;26:1753–1760."
        ),
    ]
    out, n_new = split_merged_refs(refs)
    assert out == [
        "[21] Rendle K., Abramson C. Designing qualitative research. BMJ Open. 2019;9:e030123.",
        refs[1],
    ]
    assert n_new == 0


def test_split_drops_unnumbered_carried_over_duplicate_entry():
    refs = [
        (
            "Goris, J., Braem, S., & Todd, J. (2022). Reduced primacy bias in autism. "
            "Journal of Neuroscience, 42, 3989–3999. Goschke, T. (2000). 14 Intentional "
            "Reconfiguration and Involuntary Persistence in Task Set Switching."
        ),
        (
            "Goschke, T. (2000). 14 Intentional Reconfiguration and Involuntary Persistence "
            "in Task Set Switching. Control of Cognitive Processes, 18, 331."
        ),
    ]
    out, n_new = split_merged_refs(refs)
    assert out == [
        (
            "Goris, J., Braem, S., & Todd, J. (2022). Reduced primacy bias in autism. "
            "Journal of Neuroscience, 42, 3989–3999."
        ),
        refs[1],
    ]
    assert n_new == 0


def test_split_keeps_distinct_unnumbered_work_by_same_authors_and_year():
    merged = (
        "Goschke, T. (2000). First study on cognitive control. Journal A, 1, 1-10. "
        "Goschke, T. (2000). Second study on task switching. Journal B, 2, 11-20."
    )
    refs = [
        merged,
        "Goschke, T. (2000). Third study on attention. Journal C, 3, 21-30.",
    ]
    out, n_new = split_merged_refs(refs)
    assert n_new == 1
    assert len(out) == 3


def test_split_drops_long_ellipsis_byline_carried_over_duplicate():
    refs = [
        (
            "Varese, F., Douglas, M., Dudley, R., Bowe, S., Christodoulides, T., Common, S., "
            "… & Turkington, D. (2021). Targeting dissociation using cognitive therapy. "
            "Psychology and Psychotherapy, 94(2), 247–265. https://doi.org/10.1111/papt.12304 "
            "Varese, F., Sellwood, W., Pulford, D., Awenat, Y., Bird, L., Bhutani, G., … & "
            "Bentall, R. P. (2024). Trauma-focused therapy in early psychosis: Results of a "
            "fibilidid lld il f EMDR fhiEMDRi"
        ),
        (
            "Varese, F., Sellwood, W., Pulford, D., Awenat, Y., Bird, L., Bhutani, G., … & "
            "Bentall, R. P. (2024). Trauma-focused therapy in early psychosis: Results of a "
            "feasibility randomized controlled trial of EMDR in early intervention settings. "
            "Psychological Medicine, 54(5), 874–885."
        ),
    ]
    out, n_new = split_merged_refs(refs)
    assert n_new == 0
    assert len(out) == 2
    assert out[0].endswith("10.1111/papt.12304")
    assert out[1] == refs[1]


def test_split_keeps_unnumbered_works_sharing_title_prefix():
    refs = [
        (
            "Earlier, A. (2017). Baseline study. Journal X, 1, 1–5. "
            "Smith, J., & Evans, K. (2018). The effects of regular exercise training on sleep. "
            "Journal of Sleep Research, 27(3), 123–135."
        ),
        (
            "Smith, J., & Evans, K. (2018). The effects of regular exercise training on cognition. "
            "Journal of Cognitive Neuroscience, 30(4), 456–470."
        ),
    ]
    out, n_new = split_merged_refs(refs)
    assert n_new == 1
    assert len(out) == 3
    assert "training on sleep" in out[1]
    assert "training on cognition" in out[2]


def test_repeats_listed_entry_excludes_source_segment():
    from bibr.extract.merge_split import _repeats_listed_entry, _unnumbered_entries

    refs = [
        (
            "Smith, J., & Evans, K. (2018). The effects of regular exercise training on sleep. "
            "Journal of Sleep Research, 27(3), 123–135. "
            "Doe, A. (2019). Another unrelated work."
        )
    ]
    unnumbered = _unnumbered_entries(refs)
    piece = (
        "Smith, J., & Evans, K. (2018). The effects of regular exercise training on sleep. "
        "Journal of Sleep Research, 27(3), 123–135."
    )
    assert not _repeats_listed_entry(piece, {}, unnumbered, source_index=0)


def test_split_allows_onset_after_et_al():
    refs = [
        (
            "Alpha, A., Beta, B., et al. (2019). First study on attention. "
            "Journal A, 12, 1–10. Beta, B., et al. "
            "Jones, B. (2020). Second study on memory. Journal B, 14, 11–20."
        )
    ]
    out, n_new = split_merged_refs(refs)
    assert n_new == 1
    assert len(out) == 2
    assert out[1].startswith("Jones, B. (2020)")


def test_split_unicode_uppercase_surname_byline():
    refs = [
        (
            "Öztürk, M. (2018). Prior optimization model. Journal of Optimization, 10, 1–12. "
            "https://doi.org/10.1007/s40171-021-00254-6 "
            "Çelikbilek, Y., & Adıgüzel Tüylü, A. N. (2019). Multicriteria evaluation of "
            "renewable energy sources. Flexible Services Journal, 15, 101–120."
        )
    ]
    out, n_new = split_merged_refs(refs)
    assert n_new == 1
    assert len(out) == 2
    assert out[1].startswith("Çelikbilek, Y.")


def test_split_keeps_preceding_publisher_out_of_next_byline():
    refs = [
        (
            "Doe, J. (1999). The role of education. Oxford University Press. "
            "Smith, J., & Evans, S. (2000). Something new. Journal A, 1, 1–10."
        )
    ]
    out, n_new = split_merged_refs(refs)
    assert n_new == 1
    assert out == [
        "Doe, J. (1999). The role of education. Oxford University Press.",
        "Smith, J., & Evans, S. (2000). Something new. Journal A, 1, 1–10.",
    ]


def test_split_keeps_distinct_works_with_shared_journal_suffix():
    refs = [
        (
            "Earlier, A. (2017). Baseline study. Journal X, 1, 1–5. "
            "Smith, J., & Evans, K. (2018). The effects of regular exercise training on sleep. "
            "Journal of Sleep Research."
        ),
        (
            "Smith, J., & Evans, K. (2018). The effects of regular exercise training on cognition. "
            "Journal of Sleep Research."
        ),
    ]
    out, n_new = split_merged_refs(refs)
    assert n_new == 1
    assert len(out) == 3
    assert "training on sleep" in out[1]
    assert "training on cognition" in out[2]

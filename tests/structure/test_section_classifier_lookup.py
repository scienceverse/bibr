"""Section-classifier lookup tests.

Two layers of defense for the alias-lookup contract (the table is keyed on
lowercase, whitespace-trimmed strings):

1. ``_classify_lookup`` itself is case-insensitive — direct callers can pass
   non-normalized input and still get the right answer (Plan 5 Task 14).
2. Public callers (``classify_header``, ``classify_headers_batch``) normalize
   their input before calling ``_classify_lookup`` (Plan 6 Task 7) — so the
   call-site contract is also pinned.

Together these prevent silent regressions if either layer is removed.
"""

from __future__ import annotations

import pytest

from bibr.paper_contents import CANONICAL_SECTION_ALIASES, CanonicalSection
from bibr.structure.section_classifier import (
    _classify_lookup,
    _classify_lookup_full,
    classify_header,
)
from bibr.utils.text import normalize_text


def test_classify_lookup_is_case_insensitive():
    """Direct call with non-lowercased input must still match aliases."""
    sec, score = _classify_lookup("Methods")
    assert sec == CanonicalSection.METHODS
    assert score == 1.0

    sec, score = _classify_lookup("Statistical Methods")
    assert sec in {CanonicalSection.METHODS}  # longest substring wins


@pytest.mark.parametrize(
    "header",
    [
        "Generative AI statement",
        "GENERATIVE AI USE",
        "AI Declaration",
        "AI-Assisted Tools Declaration",
        "2.14 AI use declaration",
        "AI disclosure statement",
        "Declaration of AI",
        "Declaration of generative AI and AI-assisted technologies in the writing process",
        "Declaration on the use of artificial intelligence tools",
        "Disclosure of the Use of Generative AI",
        "Use of generative artificial intelligence in manuscript preparation",
    ],
)
def test_a_statement_on_the_use_of_ai_is_end_matter(header: str):
    assert classify_header(header) == (CanonicalSection.ENDNOTE, 1.0)


@pytest.mark.parametrize(
    "header",
    [
        "AI use anxiety",
        "Types and Purposes of AI Use",
        "Use of AI tools",
        "Attitudes toward the declaration of generative AI",
        "Public statements about AI in the news",
        "AI-based simulated patients",
    ],
)
def test_ai_as_a_topic_is_not_a_statement(header: str):
    assert classify_header(header)[0] != CanonicalSection.ENDNOTE


def test_classify_lookup_uses_compiled_regex():
    """Substring path must consult the precomputed regex, not iterate aliases."""
    import bibr.structure.section_classifier as mod

    assert hasattr(mod, "_ALIAS_SUBSTRING_RE"), "module must precompile a combined alias regex"


def test_public_callers_pass_normalized_input_to_lookup(monkeypatch):
    """``classify_headers_batch`` must normalize before calling ``_classify_lookup``."""
    import bibr.structure.section_classifier as mod

    seen: list[str] = []

    real = mod._classify_lookup

    def spy(header_text):
        seen.append(header_text)
        return real(header_text)

    monkeypatch.setattr(mod, "_classify_lookup", spy)

    out = mod.classify_headers_batch(["Methods", "  RESULTS  "])
    assert out, out
    assert all(s == s.strip().lower() for s in seen), seen


def test_classify_header_normalizes_input(monkeypatch):
    """``classify_header`` (sync single-header API) must also normalize."""
    import bibr.structure.section_classifier as mod

    seen: list[str] = []

    real = mod._classify_lookup

    def spy(header_text):
        seen.append(header_text)
        return real(header_text)

    monkeypatch.setattr(mod, "_classify_lookup", spy)

    mod.classify_header("Discussion")
    assert seen == ["discussion"], seen


async def test_printed_furniture_never_reaches_the_model_or_llm_tiers():
    """Article-type kickers and badges are not sections and are not titles.

    There is no vocabulary member for "journal furniture", so the model and LLM
    tiers are forced to guess on these rows and answer TITLE confidently — which
    then seeds a false front-matter record ("SHORT COMMUNICATION" took the DOI
    row from the real record in 10.1515_ffp-2017-0016). UNKNOWN is the honest
    answer, and front matter vetoes the row again by the same list.
    """
    import bibr.structure.section_classifier as mod

    furniture = [
        "OPEN ACCESS",
        "Research Article",
        "SHORT COMMUNICATION",
        "Check for updates",
        "Article Info",
    ]

    out = await mod.classify_headers_batch_async(furniture, llm_client=None)

    assert [section for section, *_ in out] == [CanonicalSection.UNKNOWN] * len(furniture)
    assert all(source is None for *_, source in out)


async def test_furniture_guard_does_not_swallow_real_headings():
    import bibr.structure.section_classifier as mod

    out = await mod.classify_headers_batch_async(["Methods", "References"], llm_client=None)

    assert [section for section, *_ in out] == [
        CanonicalSection.METHODS,
        CanonicalSection.REFERENCES,
    ]


def test_non_english_headings_resolve_without_the_model():
    """Translated heading aliases resolve without being mistaken for title sections."""
    for header, expected in (
        ("Список литературы", CanonicalSection.REFERENCES),
        ("Kaynakça", CanonicalSection.REFERENCES),
        ("参考文献", CanonicalSection.REFERENCES),
        ("Аннотация", CanonicalSection.ABSTRACT),
        ("Özet", CanonicalSection.ABSTRACT),
        ("Kata Kunci", CanonicalSection.KEYWORDS),
        ("Hasil dan Pembahasan", CanonicalSection.RESULTS),
        ("Pendahuluan", CanonicalSection.INTRODUCTION),
    ):
        section, score = _classify_lookup(header.lower())
        assert section == expected, header
        assert score == 1.0, header


async def test_cover_sheet_labels_and_containers_never_reach_the_model_or_llm():
    """Preprint cover labels and grouping headings are not sections (#121, #123).

    A preprint server's cover page prints "Posted Date: ..." as a heading and
    the model typed it TITLE; a BMC "Declarations" block went to
    Acknowledgments; Lancet's "Research in context" box anchored the
    introduction. None of them names a section type.
    """
    import bibr.structure.section_classifier as mod

    headings = [
        "Posted Date: September 29th, 2026",
        "Word count",
        "Running title: Sleep and memory",
        "Manuscript Number: ABC-D-26-00123",
        "Authors",
        "Author(s):",
        "Disclaimer: The manuscript is the authors' accepted version",
        "Declarations",
        "Statements and Declarations",
        "Research in context",
        "Clinical Perspective",
        "What is new?",
        "What this study adds",
        "PAPER CONTEXT",
        "Abbreviations",
        "List of abbreviations:",
    ]

    out = await mod.classify_headers_batch_async(headings, llm_client=None)

    assert [section for section, *_ in out] == [CanonicalSection.UNKNOWN] * len(headings)
    assert all(source is None for *_, source in out)
    assert mod.classify_headers_batch(headings) == [(CanonicalSection.UNKNOWN, 0.0)] * len(headings)


def test_the_dates_and_versions_of_an_article_are_no_sections():
    from bibr.paper_contents import is_section_furniture_heading

    labels = [
        "Published: July 24, 2026",
        "Received November 6, 2025",
        "Submitted: 31\u2011Aug\u20112026 Accepted: 02\u2011Oct\u20112026",
        "Received: 9 June 2025 / Accepted: 10 November 2025",
        "Accepted for publication August 5, 2026.",
        # eLife's list of the versions of a paper.
        "Reviewed preprint v1",
        "Version of Record:",
    ]
    assert [label for label in labels if not is_section_furniture_heading(label)] == []

    # Headings that only begin with such a word are left to the classifier.
    headings = [
        "Received support",
        "Received pronunciation in 12 speakers",
        "Accepted: 3 proposals of the panel",
        "Published norms",
        "Published studies, 1990 to 2020",
        "Submitted manuscripts",
        "Revised model",
        "Version of record keeping",
    ]

    assert [h for h in headings if is_section_furniture_heading(h)] == []


async def test_the_heading_over_a_journals_end_matter_needs_no_model():
    """Nature's journals, PeerJ and the American Chemical Society group supplementary
    files, statements and rights under a heading of their own. A model without an answer
    for PeerJ's made it the title of a second paper."""
    import bibr.structure.section_classifier as mod

    headings = [
        "Additional information",
        "ADDITIONAL INFORMATION AND DECLARATIONS",
        "Associated Content",
        "■ ASSOCIATED CONTENT",
    ]

    out = await mod.classify_headers_batch_async(headings, llm_client=None)

    assert [(section, source) for section, _, _, source in out] == [
        (CanonicalSection.ENDNOTE, "exact_alias")
    ] * len(headings)
    # A topic that only begins with these words is no such heading.
    section, _score, trusted = _classify_lookup_full("additional information about the sample")
    assert not (section == CanonicalSection.ENDNOTE and trusted)


async def test_names_of_whole_headings_need_no_model():
    """Without a type of its own, "Transparency and openness" became an acknowledgment."""
    import bibr.structure.section_classifier as mod

    expected = {
        "2.4 Transparency and Openness Statements": CanonicalSection.OPEN_DATA,
        "OPENNESS AND TRANSPARENCY": CanonicalSection.OPEN_DATA,
        "Transparency": CanonicalSection.ACKNOWLEDGMENT,
        "2 | Study Area": CanonicalSection.METHODS,
        "Study sites:": CanonicalSection.METHODS,
    }

    out = await mod.classify_headers_batch_async(list(expected), llm_client=None)

    assert [(section, source) for section, _, _, source in out] == [
        (section, "exact_alias") for section in expected.values()
    ]
    for topic in ("transparency and openness in 12 journals", "study area and sample"):
        assert _classify_lookup_full(topic)[1:] != (1.0, True)


async def test_cover_label_guard_keeps_author_sections():
    import bibr.structure.section_classifier as mod

    out = await mod.classify_headers_batch_async(
        ["Author contributions", "Authors' contributions", "Contributors"], llm_client=None
    )

    assert [section for section, *_ in out] == [CanonicalSection.AUTHOR_CONTRIBUTIONS] * 3


_AUTHOR_METADATA_HEADINGS = (
    "Correspondence to:",
    "Correspondence to: Dr Jane Doe; jane@example.org",
    "Corresponding author",
    "*Corresponding author",
    "* Corresponding author: jane@example.org",
    "† Corresponding author.",
    "Corresponding authors",
    "Corresponding author’s address",
    "Address for correspondence:",
    "Author details",
    "Authors’ information",
    "Authors' information",
    "Author information",
    "Author Affiliations",
    "Affiliations:",
    "Authors and Affiliations",
    "About the authors",
    "About the Author(s)",
    "Information about the authors",
    "Информация об авторах:",
    "Сведения об авторе",
    "Информация об авторе / Information about the author",
    "Notes on contributors",
    "Biographical note",
    "Author biographies",
    "ORCID",
    "ORCID iD",
    "ORCID iDs",
    "Author ORCIDs",
    "Authors’ ORCID iDs",
    "Endereço para correspondência",
    "Correspondencia:",
    "Autor para correspondência",
    "Korrespondenzadresse",
    "Auteur correspondant",
)
_NOT_AUTHOR_METADATA_HEADINGS = (
    "Acknowledgments",
    "Author contributions",
    "Authors' contributions",
    "Contributors",
    "Author note",
    "Author Notes",
    "Author summary",
    "Authorship",
    "Correspondence analysis",
    "Correspondence analysis of the survey",
    "Correspondence between the scales",
    "Corresponding author contributions",
    "Affiliations of the participants",
    "Institutional affiliations and funding",
    "Biography",
    "Information about the sample",
    "About the study",
    "ORCID coverage in the sample",
    "Contact",
    "Notes",
    "Funding",
    "Introduction",
)


async def test_author_metadata_headings_are_notes_about_the_authors():
    """Where to write to an author, author details, affiliations, biographies
    and ORCID iDs are footnotes, not acknowledgments. The alias table used to file
    "Corresponding author" and "ORCID iDs" there, and a model that has to
    answer does the same for the other wordings; the address or the biography
    then counted as acknowledgment text."""
    import bibr.structure.section_classifier as mod
    from bibr.paper_contents import is_author_metadata_heading, is_section_furniture_heading

    headings = list(_AUTHOR_METADATA_HEADINGS)
    assert [h for h in headings if not is_author_metadata_heading(h)] == []
    assert all(is_section_furniture_heading(h) for h in headings)

    out = await mod.classify_headers_batch_async(headings, llm_client=None)

    assert [section for section, *_ in out] == [CanonicalSection.FOOTNOTE] * len(headings)
    assert all(source == "exact_alias" for *_, source in out)
    assert mod.classify_headers_batch(headings) == [(CanonicalSection.FOOTNOTE, 1.0)] * len(
        headings
    )


def test_headings_that_only_resemble_author_metadata_are_left_to_the_classifier():
    """A method ("Correspondence analysis"), a body topic or an APA author note
    is not an author-metadata label."""
    from bibr.paper_contents import is_author_metadata_heading

    assert [h for h in _NOT_AUTHOR_METADATA_HEADINGS if is_author_metadata_heading(h)] == []


def test_the_acknowledgment_aliases_hold_no_author_metadata_heading():
    for header in ("corresponding author", "corresponding authors", "orcid id", "orcid ids"):
        section, _score, trusted = _classify_lookup_full(header)
        assert not (section == CanonicalSection.ACKNOWLEDGMENT and trusted), header
    for header in ("acknowledgments", "acknowledgements"):
        assert _classify_lookup_full(header)[0] == CanonicalSection.ACKNOWLEDGMENT


def test_declaration_block_subheadings_resolve_by_alias():
    """The BMC/Springer "Declarations" block's sub-headings type by alias (#121)."""
    for header, expected in (
        ("ethics approval and consent to participate", CanonicalSection.ETHICS),
        ("consent for publication", CanonicalSection.ETHICS),
        ("availability of data and materials", CanonicalSection.OPEN_DATA),
        ("competing interests", CanonicalSection.COI),
        ("grant disclosures", CanonicalSection.FUNDING),
        ("generative ai disclosure", CanonicalSection.ENDNOTE),
        ("transparency declarations", CanonicalSection.COI),
        ("contributors", CanonicalSection.AUTHOR_CONTRIBUTIONS),
    ):
        section, score, trusted = _classify_lookup_full(header)
        assert section == expected, header
        assert trusted, header


async def test_disclosure_topics_do_not_turn_into_conflict_statements(monkeypatch):
    import bibr.structure.section_classifier as mod

    async def available():
        return object()

    async def predict(items):
        return [(CanonicalSection.COI, 0.99, True) for _ in items]

    monkeypatch.setattr(mod, "_get_trained_model_async", available)
    monkeypatch.setattr(mod, "_classify_trained_batch", predict)
    result = await mod.classify_headers_batch_async(
        [
            "Mutual self-disclosure and social support",
            "Competing hypotheses",
            "Theme 3: Disclosure to colleagues",
            "Author disclosures",
            "Self-disclosure of competing interests",
        ]
    )
    assert [r[0] for r in result] == [CanonicalSection.UNKNOWN] * 3 + [CanonicalSection.COI] * 2
    assert classify_header("Effects of AI disclosure on trust")[0] == CanonicalSection.UNKNOWN


def test_substring_coverage_adds_up_hits_of_the_same_type():
    # "ethics" (6) + "consent to participate" (22) cover 28 of 42 characters;
    # the longest alias alone covers only 0.52, below the trust bar.
    section, score, trusted = _classify_lookup_full("ethics approval and consent to participate")
    assert (section, score, trusted) == (CanonicalSection.ETHICS, 0.95, True)
    # A single generic hit inside a long heading stays untrusted.
    section, _score, trusted = _classify_lookup_full("a model of memory consolidation in sleep")
    assert not trusted


def test_float_lists_after_references_are_figure_sections():
    for header in ("figure legends", "figure captions", "legends to figures", "tables and figures"):
        section, score = _classify_lookup(header)
        assert (section, score) == (CanonicalSection.FIGURE, 1.0), header


def test_more_non_english_section_names_resolve_by_alias():
    """Italian, Dutch, Swedish, Portuguese, Spanish and Indonesian headings (#121, #124)."""
    for header, expected in (
        ("riassunto", CanonicalSection.ABSTRACT),
        ("samenvatting", CanonicalSection.ABSTRACT),
        ("sammanfattning", CanonicalSection.ABSTRACT),
        ("bibliografia", CanonicalSection.REFERENCES),
        ("riferimenti bibliografici", CanonicalSection.REFERENCES),
        ("referências bibliográficas", CanonicalSection.REFERENCES),
        ("literatuur", CanonicalSection.REFERENCES),
        ("introduzione", CanonicalSection.INTRODUCTION),
        ("inleiding", CanonicalSection.INTRODUCTION),
        ("materiali e metodi", CanonicalSection.METHODS),
        ("risultati", CanonicalSection.RESULTS),
        ("discussione", CanonicalSection.DISCUSSION),
        ("conclusioni", CanonicalSection.DISCUSSION),
        ("kesimpulan dan saran", CanonicalSection.DISCUSSION),
    ):
        section, score = _classify_lookup(header)
        assert (section, score) == (expected, 1.0), header


def test_imrad_part_names_in_other_languages_resolve_by_alias():
    """The printed part names of research papers in the languages the table
    serves, including the longer forms some journals print. Results merged
    with discussion is results; conclusions are discussion."""
    for header, expected in (
        ("Материалы и методы исследования", CanonicalSection.METHODS),
        ("Материалы и методы", CanonicalSection.METHODS),
        ("Результаты исследования и их обсуждение", CanonicalSection.RESULTS),
        ("Результаты исследования", CanonicalSection.RESULTS),
        ("Заключение", CanonicalSection.DISCUSSION),
        ("Висновки", CanonicalSection.DISCUSSION),
        ("Матеріали та методи", CanonicalSection.METHODS),
        ("Wprowadzenie", CanonicalSection.INTRODUCTION),
        ("Materiał i metody", CanonicalSection.METHODS),
        ("Wyniki", CanonicalSection.RESULTS),
        ("Wnioski", CanonicalSection.DISCUSSION),
        ("Einführung", CanonicalSection.INTRODUCTION),
        ("Material und Methoden", CanonicalSection.METHODS),
        ("Fazit für die Praxis", CanonicalSection.DISCUSSION),
        ("Matériel et méthodes", CanonicalSection.METHODS),
        ("Résultats et discussion", CanonicalSection.RESULTS),
        ("Materiales y métodos", CanonicalSection.METHODS),
        ("Resultados y discusión", CanonicalSection.RESULTS),
        ("Conclusión", CanonicalSection.DISCUSSION),
        ("Referencial teórico", CanonicalSection.INTRODUCTION),
        ("Métodos", CanonicalSection.METHODS),
        ("Resultados e discussão", CanonicalSection.RESULTS),
        ("Considerações finais", CanonicalSection.DISCUSSION),
        ("Metodo", CanonicalSection.METHODS),
        ("Latar belakang", CanonicalSection.INTRODUCTION),
        ("Metode", CanonicalSection.METHODS),
        ("Hasil", CanonicalSection.RESULTS),
        ("Gereç ve yöntem", CanonicalSection.METHODS),
        ("Sonuç", CanonicalSection.DISCUSSION),
        ("材料与方法", CanonicalSection.METHODS),
        ("结论", CanonicalSection.DISCUSSION),
        ("المقدمة", CanonicalSection.INTRODUCTION),
        ("النتائج", CanonicalSection.RESULTS),
    ):
        section, score = classify_header(header)
        assert (section, score) == (expected, 1.0), header


def test_numbered_and_merged_non_english_part_names_are_trusted():
    for header, expected in (
        ("2. Материалы и методы исследования", CanonicalSection.METHODS),
        ("III. MATERIAL E MÉTODOS", CanonicalSection.METHODS),
        ("一、材料与方法", CanonicalSection.METHODS),
        ("Diskussion und Schlussfolgerungen", CanonicalSection.DISCUSSION),
    ):
        section, _score, trusted = _classify_lookup_full(normalize_text(header))
        assert (section, trusted) == (expected, True), header


def test_every_alias_is_normalized_and_names_one_type():
    owners: dict[str, set[CanonicalSection]] = {}
    for section, aliases in CANONICAL_SECTION_ALIASES.items():
        for alias in aliases:
            assert alias == normalize_text(alias), alias
            owners.setdefault(alias, set()).add(section)
    assert {alias for alias, types in owners.items() if len(types) > 1} == set()

"""A sentence of the text that says where the data are, for papers without a statement."""

from __future__ import annotations

import pytest

from bibr.extract.data_sentence import Offer, add_data_sentence, offer_in, told_in
from bibr.extract.field_decisions import field_decisions_of
from bibr.extract.integrity_statements import (
    apply_integrity_resolution,
    render_integrity_statement,
    resolve_integrity_statements,
)
from bibr.models import PaperMetadata
from bibr.paper_contents import CanonicalSection, PaperContents, PaperSection, PaperSentence
from bibr.processing_warnings import WarningCode

_OSF = "https://osf.io/ab1cd/"


@pytest.mark.parametrize(
    "text",
    [
        f"All data and materials for both studies have been made available at {_OSF}.",
        "Code and data can be found at https://github.com/example/tides",
        "The deidentified data were deposited in the Open Science Framework.",
        "The data will be made publicly available on our project page on OSF upon publication.",
        "The dataset may be downloaded from Zenodo.",
        "Additional data are available on request.",
        # Its own part of a longer sentence.
        "The study was not preregistered but all code and raw data are available on OSF.",
        f"Table 1 describes the samples, and data and code can be found at {_OSF}.",
        # The last thing listed is none of them.
        f"The preregistration, data, and analysis plan are available at {_OSF}.",
        f"Raw and cleaned data, as well as the questionnaire, can be found at {_OSF}.",
        "All data, recordings, and materials are available on OSF.",
        "The scales are described in the supplement; the data are available upon request.",
        # One subject, two verbs.
        "Data, code, and other files are not public yet, and will be made available on OSF.",
        "The data are not publicly accessible, but they are available upon request.",
        "The dataset is large, and it is available on OSF.",
        "Data are not publicly accessible, but are available upon reasonable request.",
        "The data that we are allowed to share are available on OSF.",
        "The data (which were coded twice) are available on OSF.",
        "The data on ages (see the list of materials) are available on OSF.",
        "The full set of data has been uploaded to OSF.",
        f"An anonymized version of the data is available at {_OSF}.",
        f"Availability of materials: Data can be downloaded here: {_OSF}",
        f"On our project page ({_OSF}), all data are available.",
        f"At {_OSF}, all data are available.",
        "The data that support the findings are available from the corresponding author, J. Doe.",
        "The data can be obtained by contacting the first author.",
    ],
)
def test_a_sentence_that_offers_data(text):
    assert offer_in(text) == Offer(names_data=True, has_verb=True)


@pytest.mark.parametrize(
    "text",
    [
        "The R script for this analysis is available at osf.io/ab1cd.",
        "All of the stimuli can be found in our repository.",
        "The full list of materials can be downloaded from OSF.",
        "The model syntax is provided on OSF.",
        "The codebook has been posted on OSF.",
        # In brackets.
        f"The video was paused (the stimuli can be found here: {_OSF}).",
        f"Supplementary data of both studies, as well as the script, are available at {_OSF}.",
        "All models were written in Python code, which will be made available on GitHub.",
        "All models were written in Python code (version 3), which can be found on GitHub.",
        "All results can be reproduced with the data and the script that are shared on OSF.",
        f"The full set of materials has been uploaded to OSF ({_OSF}).",
        "The study materials can be requested from the authors.",
        # Data are named, but not offered.
        "We collected data online, and the script is available on OSF.",
        "Data were collected online, and the script is available on OSF.",
        "The data analysis script is available on OSF.",
    ],
)
def test_a_sentence_that_offers_code_or_materials(text):
    assert offer_in(text) == Offer(names_data=False, has_verb=True)


@pytest.mark.parametrize(
    ("text", "names_data"),
    [
        (f"Preprint, data, and supplementary materials: {_OSF}", True),
        (f"Deposit data - {_OSF}", True),
        (f"The guide shows how to save the results (code available at {_OSF}).", False),
        (f"Figure 1. Arrivals by country. Data and code available at {_OSF}.", True),
        (
            f"Raw data of both studies, the questionnaires in all languages, and scripts: {_OSF}",
            True,
        ),
    ],
)
def test_a_list_with_an_address(text, names_data):
    assert offer_in(text) == Offer(names_data, has_verb=False)


@pytest.mark.parametrize(
    "text",
    [
        # Supplements, which a journal prints below every article.
        "The Supplementary Material for this article can be found online at https://example.org/1.",
        "Supplementary data to this article can be found online at https://doi.org/10.1234/ab.",
        "Supplemental data for this article can be accessed at https://doi.org/10.1234/ab.",
        f"Supporting materials: {_OSF}",
        "Additional material is published at https://doi.org/10.1234/ab.",
        # Something else is offered.
        f"The manuscript is available at {_OSF}.",
        f"The database is available at {_OSF}.",
        f"We analysed the data of Doe et al. (2010), which can be accessed at {_OSF}.",
        f"The preregistration of the data is available at {_OSF}.",
        f"The data analysis plan is available at {_OSF}.",
        f"The questionnaire used to collect data is available at {_OSF}.",
        f"Participants saw 120 images available for free at {_OSF}.",
        "The data are easy to record, and the methods are available in our repository.",
        f"A subset of the data comes from a study with a preregistration available at {_OSF}.",
        # Where the authors had them from, and how they give them.
        "The data were obtained from the archive of the ministry (https://example.org).",
        "Data are provided as means and were analysed in Prism (https://example.org).",
        # Data of others.
        "Several datasets are now available in repositories such as OpenNeuro.",
        # No place, or the place of something else.
        "Data are available for 230 participants.",
        "In many cases, the data are readily available.",
        f"Data are available for all{' participants of the study' * 15} ({_OSF}).",
        f"The measures are in the preregistration ({_OSF}), and all materials are available here.",
        # A citation with its DOI.
        "Doe, J. (2022). Norms and data for tides. Journal of Tides, 5(1). DOI: "
        "https://doi.org/10.1234/tides.194",
    ],
)
def test_a_sentence_that_offers_none(text):
    assert offer_in(text) is None


def test_only_the_sentences_of_a_row_that_offer_something_are_told():
    note = "Correspondence to Jane Doe, Room 309."
    offer = f"Data and code are available at {_OSF}."
    materials = "The materials can be found on OSF."

    assert told_in(f"{note} {offer} We thank John Roe.") == offer
    assert told_in(f"{offer} It is large. {materials} We thank John Roe.") == (
        f"{offer} It is large. {materials}"
    )
    # Not cut behind "no." or in an address.
    for text in (
        "The data are available in a repository under accession no. AB123.",
        "The data are available on request from the first author (doe@example. edu).",
        _OSF,
    ):
        assert told_in(text) == text


def _paper(*sections) -> PaperContents:
    """``sections``: ``(header, type, [text, ...])``; every text is a paragraph of its own."""
    rows: list[PaperSentence] = []
    made = []
    for number, (header, kind, texts) in enumerate(sections, start=1):
        made.append(PaperSection(number, header, 1, None, kind, 1.0, "exact_alias"))
        for text in texts:
            at = len(rows) + 1
            rows.append(PaperSentence(at, text, number, at, page_number=number))
    return PaperContents(sentences=rows, sections=made, tables=[], links=[], sections_text={})


def _statement(contents: PaperContents) -> str | None:
    resolution = resolve_integrity_statements(contents, mode="shadow")
    return render_integrity_statement(
        contents, add_data_sentence(contents, resolution), "data_availability"
    )


_METHODS = CanonicalSection.METHODS
_CODE = "The analysis script can be found on GitHub."
_DATA = f"Raw data can be found at {_OSF}."


def test_the_sentence_fills_an_empty_statement():
    contents = _paper(("Methods", _METHODS, ["We asked 40 people.", _DATA, "They were paid."]))
    metadata = PaperMetadata(doi="", title="Tides")

    resolution = resolve_integrity_statements(contents, mode="shadow")
    assert resolution.candidate_indices("data_availability") == ()
    resolution = add_data_sentence(contents, resolution)
    apply_integrity_resolution(contents, metadata, resolution)

    assert metadata.data_availability == _DATA
    assert field_decisions_of(metadata).sources()["data_availability"] == "lexical_anchor"
    warning = contents.processing_warnings[0]
    assert (warning.code, len(contents.processing_warnings)) == (
        WarningCode.STATEMENT_LEXICAL_FALLBACK,
        1,
    )
    candidate = resolution.candidates[-1]
    assert (candidate.heading, candidate.pages, candidate.text_ids) == ("Methods", (1,), (2,))


def test_a_statement_that_was_found_stays():
    given = "Data availability: The data are kept in the archive of the institute."
    contents = _paper(
        ("Methods", _METHODS, [_DATA]), ("Declarations", CanonicalSection.UNKNOWN, [given])
    )
    resolution = resolve_integrity_statements(contents, mode="shadow")

    assert add_data_sentence(contents, resolution) is resolution
    assert _statement(contents) == given


def test_a_paper_without_such_a_sentence_stays_empty():
    contents = _paper(("Methods", _METHODS, ["We asked 40 people."]))
    resolution = resolve_integrity_statements(contents, mode="shadow")

    assert add_data_sentence(contents, resolution) is resolution


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (_CODE, _DATA, _DATA),
        (_DATA, "All data can be found on OSF.", _DATA),
        (f"Data and code: {_OSF}", _DATA, _DATA),
        (f"{_CODE} {_DATA}", f"Data: {_OSF}", f"{_CODE} {_DATA}"),
        # Naming data counts for more than having a verb.
        (_CODE, f"Data: {_OSF}", f"Data: {_OSF}"),
    ],
)
def test_which_of_two_sentences_is_taken(first, second, expected):
    contents = _paper(
        ("Methods", _METHODS, [first]), ("Results", CanonicalSection.RESULTS, [second])
    )

    assert _statement(contents) == expected


def test_only_the_telling_part_of_a_row_is_the_statement():
    note = f"Correspondence to Jane Doe. Raw  data can be\nfound at {_OSF}. We thank John Roe."

    assert _statement(_paper(("Methods", _METHODS, [note]))) == _DATA


def test_such_sentences_next_to_each_other_are_one_statement():
    more = "The stimuli can be found on OSF."
    other = "We asked 40 people."
    contents = _paper(("Methods", _METHODS, [other, _CODE, _DATA, more, other, _CODE]))

    assert _statement(contents) == f"{_CODE} {_DATA} {more}"


def test_a_neighbour_in_another_section_is_left_out():
    contents = _paper(
        ("Methods", _METHODS, [_CODE]),
        ("Results", CanonicalSection.RESULTS, [_DATA]),
        ("Discussion", CanonicalSection.DISCUSSION, [_CODE]),
    )

    assert _statement(contents) == _DATA


@pytest.mark.parametrize(
    "held",
    [
        "The raw data cannot be made publicly available.",
        "However, the raw data will not be shared.",
        "The data were collected on the condition that they will not be openly shared.",
        "The raw data are not yet accessible.",
        "The recipes and the code can not be made available.",
        "The data could not be deposited in an archive.",
        "The data may not be disclosed.",
        "The stimuli would not be released by their owners.",
        "The code is not public.",
        "The materials cannot be distributed.",
        "The raw data cannot be posted online.",
        "The raw data will not be provided.",
        "The raw data cannot be published.",
        # Who does not give them.
        "We show the code but do not share participant data.",
        "The authors could not release the raw data.",
        "We can not distribute the raw data.",
        "We may not disclose the raw data.",
        "We will not post the raw data.",
        "We would not publish the raw data without their consent.",
        "We are unable to deposit the raw data.",
        "It is not possible to share the raw data.",
        "We are not permitted to publicly share the raw data.",
        "We are not allowed to share the stimuli.",
        "We are not able to make the raw data accessible.",
        "It is not feasible to make the code openly available.",
        "It is not feasible to make the code public.",
    ],
)
def test_what_is_held_back_goes_with_the_sentence_beside_it(held):
    other = "We asked 40 people."
    for told in ([_CODE, held], [held, _CODE]):
        statement = " ".join(told)
        assert _statement(_paper(("Methods", _METHODS, [other, *told, other]))) == statement
        assert told_in(f"{other} {statement} {other}") == statement


@pytest.mark.parametrize(
    "beside",
    [
        "Ages were not available for two of the data sets.",
        "The preprint is not available yet.",
        "The data do not provide evidence for this view.",
        "The two data sets do not share any items.",
        "The two studies do not share the same materials.",
        "We do not make assumptions about the data.",
        "Using the same materials, we could not publish the first study.",
    ],
)
def test_a_neighbour_that_holds_nothing_back_is_left_out(beside):
    assert _statement(_paper(("Methods", _METHODS, [beside, _CODE, beside]))) == _CODE
    assert told_in(f"{beside} {_CODE} {beside}") == _CODE


def test_what_is_held_back_elsewhere_is_left_out():
    held = "The raw data cannot be shared."
    other = "We asked 40 people."
    assert _statement(_paper(("Methods", _METHODS, [other, held]))) is None

    for rows in ([_CODE, other, held], [held, other, _CODE], [_CODE, f"{other} {held} {other}"]):
        assert _statement(_paper(("Methods", _METHODS, rows))) == _CODE
        assert told_in(" ".join(rows)) == _CODE
    contents = _paper(("Methods", _METHODS, [_CODE]), ("Results", CanonicalSection.RESULTS, [held]))
    assert _statement(contents) == _CODE


@pytest.mark.parametrize(
    ("text", "following", "expected"),
    [
        ("All data can be found on OSF:", _OSF, f"All data can be found on OSF: {_OSF}"),
        # Only the address names the place.
        ("All stimuli can be found here:", _OSF, f"All stimuli can be found here: {_OSF}"),
        # Nothing is missing.
        ("All data can be found on OSF.", _OSF, "All data can be found on OSF."),
        (f"All data can be found at {_OSF}", _OSF, f"All data can be found at {_OSF}"),
        ("All data can be found on OSF:", "We asked 40 people.", "All data can be found on OSF:"),
    ],
)
def test_an_address_in_the_next_row(text, following, expected):
    assert _statement(_paper(("Methods", _METHODS, [text, following]))) == expected


def test_an_address_in_another_section_is_left_out():
    text = "All data can be found on OSF:"
    contents = _paper(("Methods", _METHODS, [text]), ("Results", CanonicalSection.RESULTS, [_OSF]))

    assert _statement(contents) == text


def test_references_and_formulas_are_passed_over():
    contents = _paper(("References", CanonicalSection.REFERENCES, [_DATA]))
    assert _statement(contents) is None

    contents = _paper(("Methods", _METHODS, [_DATA]))
    contents.sentences[0].is_display_formula = True
    assert _statement(contents) is None

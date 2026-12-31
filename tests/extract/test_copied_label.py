"""The abstract of an XL run without the heading word a small model copied with it.

All titles and texts below are invented.
"""

from unittest import mock

import pytest

from bibr.clients.prompts import fence, fence_boundary
from bibr.extract.copied_label import without_copied_label
from bibr.paper_contents import PaperSentence
from bibr.schemas import AuthorLLM, CoreMetadataLLM

from .test_core_metadata_author_guards import _candidate, _contents, _extractor, _resolution

_TITLE = "Seasonal colour change in small allotment gardens"
_BODY = "Allotment gardens are used in many towns to teach plant biology to children."
_ENDE = "Schulgärten werden in vielen Städten genutzt, um Kindern Pflanzenkunde zu zeigen."


@pytest.mark.parametrize(
    "copied",
    [
        f"Abstract. {_BODY}",
        f"Abstract: {_BODY}",
        f"Abstract—{_BODY}",
        f"ABSTRACT {_BODY}",
        f"RESUMO: {_BODY}",
        f"Summary: {_BODY}",
        f"【摘要】 {_BODY}",
        f"[摘 要] {_BODY}",
    ],
)
def test_a_punctuated_or_capital_label_goes(copied):
    assert without_copied_label(copied, []) == _BODY


@pytest.mark.parametrize(
    ("label", "body"), [("Abstract", _BODY), ("Zusammenfassung", _ENDE), ("Resumen", _BODY)]
)
def test_a_bare_label_goes_where_the_page_prints_the_text_without_it(label, body):
    # The row is a line of the page: it can end sooner and hold another space.
    row = body.replace(" ", "  ", 1)[:60]
    assert without_copied_label(f"{label} {body}", [_TITLE, row]) == body
    assert without_copied_label(f"{label} {body}", [_TITLE]) == f"{label} {body}"


@pytest.mark.parametrize(
    "printed",
    [
        "Abstract Meaning Representation (AMR) is a graph that shows who does what to whom.",
        "Abstract-level features are used to sort papers about gardens by their topic.",
        "Summary statistics of forty gardens show how leaves change over the season.",
    ],
)
def test_a_first_word_of_the_text_stays(printed):
    assert without_copied_label(printed, [printed]) == printed


def test_a_line_of_the_prompt_goes_and_a_heading_alone_is_no_abstract():
    prompt = fence(fence_boundary("title_keywords", _BODY), "Abstract")
    copied = " ".join(prompt.split("START ---\n")[1].split())
    assert copied.startswith("Abstract --- ") and copied.endswith(" END ---")

    assert without_copied_label(copied, []) == ""
    assert without_copied_label(copied.replace("Abstract", _BODY), []) == _BODY


@pytest.mark.parametrize(
    ("copied", "abstract"),
    [
        (f"Abstract {_BODY}", _BODY),
        ("Abstract --- 8ce960542d974630b37e675f37da5b86 END ---", ""),
        (_BODY, _BODY),
    ],
)
async def test_the_language_models_abstract_is_taken_without_its_label(copied, abstract):
    resolution = _resolution(
        _candidate("c1", _TITLE, roles=frozenset({"title", "heading"}), text_ids=(1,)),
        _candidate("c2", "Mira Ellison", roles=frozenset({"byline"}), text_ids=(2,)),
        _candidate("c3", _BODY, roles=frozenset({"abstract"}), text_ids=(3,)),
    )
    sentences = [
        PaperSentence(1, _TITLE, 1, 1),
        PaperSentence(2, "Mira Ellison", 1, 2),
        PaperSentence(3, _BODY, 1, 3),
    ]
    answer = CoreMetadataLLM(
        title=_TITLE, authors=[AuthorLLM(given="Mira", family="Ellison")], abstract=copied
    )
    extractor = _extractor(resolution, answer, contents=_contents(sentences=sentences))
    extractor._classify_paper = mock.AsyncMock(return_value=("empirical", None, None, None, None))

    metadata = await extractor.extract()

    assert (metadata.abstract or "") == abstract

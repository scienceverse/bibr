"""Links checked against the PDF's own link annotations (bibr.structure.annotation_links)."""

import pytest

from bibr.paper_contents import PaperSentence, PaperURLLink
from bibr.structure.annotation_links import add_annotated_links, repair_links


def _not_refs(section_id):
    return section_id == 9


def _link(url, text_id=0, section_id=0, table_id=None):
    return PaperURLLink(
        url=url, section_id=section_id, paragraph_id=text_id, text_id=text_id, table_id=table_id
    )


def _sent(text_id, text, section_id=0):
    return PaperSentence(text_id=text_id, text=text, section_id=section_id, paragraph_id=text_id)


@pytest.mark.parametrize(
    ("printed", "target"),
    [
        ("https://BioRender.com/raOoidx", "https://BioRender.com/ra0oidx"),
        ("https://doi.org/10.7717/peerl.21463/fig-1", "https://doi.org/10.7717/peerj.21463/fig-1"),
        (
            "https://www.youtube.com/watch?v=HlgQKH3Y1VE",
            "https://www.youtube.com/watch?v=HIgQKH3Y1VE",
        ),
        ("https://BioRender.com/nlaeyk", "https://BioRender.com/nllaeyk"),
    ],
)
def test_a_misread_link_takes_its_annotated_target(printed, target):
    links = [_link(printed)]
    assert repair_links(links, [target], _not_refs) == 1
    assert links[0].url == target


@pytest.mark.parametrize(
    ("printed", "targets"),
    [
        # two deposits, not one misread
        ("https://doi.org/10.5281/zenodo.1234", ["https://doi.org/10.5281/zenodo.1235"]),
        # another host
        ("https://www.example.org/ra0oidx", ["https://BioRender.com/ra0oidx"]),
        # two targets as near: ambiguous
        (
            "https://BioRender.com/abcdefx",
            ["https://BioRender.com/abcdefy", "https://BioRender.com/abcdefz"],
        ),
        # too far
        ("https://BioRender.com/wp-q-65", ["https://BioRender.com/wpqry65"]),
    ],
)
def test_a_link_is_left_as_printed_without_one_near_target(printed, targets):
    links = [_link(printed)]
    assert repair_links(links, targets, _not_refs) == 0
    assert links[0].url == printed


def test_no_repair_in_a_reference_list_or_a_table():
    links = [
        _link("https://BioRender.com/raOoidx", section_id=9),
        _link("https://BioRender.com/raOoidx", table_id=1),
    ]
    assert repair_links(links, ["https://BioRender.com/ra0oidx"], _not_refs) == 0


def test_a_printed_target_no_link_covers_is_added():
    links = []
    sents = [_sent(0, "Expression from gtexportal. org/home/ was used.")]
    assert add_annotated_links(links, sents, ["https://gtexportal.org/home/"], _not_refs) == 1
    assert (links[0].url, links[0].link_text, links[0].text_id) == (
        "https://gtexportal.org/home/",
        "gtexportal.org/home",
        0,
    )


def test_a_link_cut_short_of_a_target_its_sentence_prints_whole_is_completed():
    target = "https://osf.io/uak97/?view_only=80b0fdb3859545dd9760d4f60f257878"
    links = [_link("https://osf.io/uak97/?view_only=80b0fdb3859545")]
    sents = [
        _sent(0, "On OSF (https://osf.io/uak97/?view_only=80b0fdb3859545 dd9760d4f60f257878).")
    ]
    assert add_annotated_links(links, sents, [target], _not_refs) == 1
    assert [link.url for link in links] == [target]


@pytest.mark.parametrize(
    ("sentences", "links"),
    [
        # the target is not printed: an annotation on words
        ([_sent(0, "See the code repository here.")], []),
        # printed in the reference list
        ([_sent(0, "github.com/org/hidden-target", section_id=9)], []),
        # a link found already covers it
        (
            [_sent(0, "at https://github.com/org/hidden-target/tree/main")],
            [_link("https://github.com/org/hidden-target/tree/main")],
        ),
    ],
)
def test_nothing_is_added_for_a_target_not_printed_or_covered(sentences, links):
    before = list(links)
    assert (
        add_annotated_links(links, sentences, ["https://github.com/org/hidden-target"], _not_refs)
        == 0
    )
    assert links == before

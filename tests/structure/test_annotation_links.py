"""Links checked against the PDF's own link annotations (bibr.structure.annotation_links)."""

import pytest

from bibr.paper_contents import PaperContents, PaperSentence, PaperURLLink
from bibr.structure.annotation_links import (
    add_annotated_links,
    add_furniture_links,
    clean_target,
    repair_links,
)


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


@pytest.mark.parametrize(
    ("printed", "target"),
    [
        ("https://doi.org/10.1234/XYZ", "http://dx.doi.org/10.1234/xyz"),
        ("https://doi.org/10.17605/OSF.IO/AB12C", "https://osf.io/ab12c"),
        ("https://example.org/preprints/10.1234/XYZ", "https://doi.org/10.1234/XYZ"),
    ],
)
def test_link_inside_a_printed_url_is_not_another_mention(printed, target):
    links = [_link(printed)]
    assert add_annotated_links(links, [_sent(0, printed)], [target], _not_refs) == 0
    assert [link.url for link in links] == [printed]


def test_link_also_printed_independently_is_recovered():
    url = "https://doi.org/10.17605/OSF.IO/AB12C"
    links = [_link(url)]
    sentences = [_sent(0, url), _sent(1, "See osf.io/ab12c.")]
    assert add_annotated_links(links, sentences, ["https://osf.io/ab12c"], _not_refs) == 1
    assert links[-1].text_id == 1


def test_a_link_cut_short_of_a_target_its_sentence_prints_whole_is_completed():
    target = "https://osf.io/uak97/?view_only=80b0fdb3859545dd9760d4f60f257878"
    links = [_link("https://osf.io/uak97/?view_only=80b0fdb3859545")]
    sents = [
        _sent(0, "On OSF (https://osf.io/uak97/?view_only=80b0fdb3859545 dd9760d4f60f257878).")
    ]
    assert add_annotated_links(links, sents, [target], _not_refs) == 1
    assert [link.url for link in links] == [target]


@pytest.mark.parametrize(("section_id", "formula"), [(9, False), (0, True)])
def test_short_link_in_an_excluded_sentence_is_not_completed(section_id, formula):
    short = "https://example.org/shared"
    target = short + "-dataset"
    links = [_link(short, section_id=section_id)]
    sent = _sent(0, short + "- dataset", section_id)
    sent.is_display_formula = formula
    assert add_annotated_links(links, [sent], [target], _not_refs) == 0
    assert links[0].url == short


@pytest.mark.parametrize(
    ("found", "printed"),
    [
        ("https://doi.or", "https://doi.or g/10.1002/sim.784-x"),
        ("https://doi.org/", "https://doi. org/ 10. 1002/sim. 784-x"),
    ],
)
def test_a_reference_link_cut_inside_its_host_is_completed(found, printed):
    target = "https://doi.org/10.1002/sim.784-x"
    links = [_link(found, text_id=0, section_id=9), _link(found, text_id=1, section_id=9)]
    sents = [_sent(0, f"Chinn, S. {printed}", 9), _sent(1, "Doe, J. https://doi. org/", 9)]
    assert add_annotated_links(links, sents, [target], _not_refs) == 1
    assert [link.url for link in links] == [target, found]


@pytest.mark.parametrize(("section_id", "formula"), [(9, False), (0, True)])
def test_excluded_prefix_does_not_hide_a_target_printed_in_the_body(section_id, formula):
    short = "https://osf.io/abcd?view_only=80b0"
    target = short + "123456789abc"
    excluded = _sent(0, short + " 123456789abc", section_id)
    excluded.is_display_formula = formula
    body = _sent(1, f"See {target}.", section_id=2)
    links = [_link(short, section_id=section_id)]

    assert add_annotated_links(links, [excluded, body], [target], _not_refs) == 1
    assert [(link.url, link.text_id) for link in links] == [(short, 0), (target, 1)]
    assert add_annotated_links(links, [excluded, body], [target], _not_refs) == 0


@pytest.mark.parametrize(
    "prefix",
    [
        _link("https://example.org/shared"),
        _link("https://example.org/shared", text_id=None, table_id=1),
        PaperURLLink(url="https://example.org/shared", section_id=0, where="furniture"),
    ],
)
def test_body_and_non_sentence_prefixes_still_cover_a_longer_target(prefix):
    target = "https://example.org/shared/data"
    sentences = [_sent(0, prefix.url), _sent(1, target)]
    links = [prefix]
    assert add_annotated_links(links, sentences, [target], _not_refs) == 0
    assert [link.url for link in links] == ["https://example.org/shared"]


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


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("http://www.reaxys.com/x/y)", "http://www.reaxys.com/x/y"),
        ("https://cohesindb.iam.u-tokyo.ac.jp/;", "https://cohesindb.iam.u-tokyo.ac.jp/"),
        ("https://doi.org/10.1234/abc.def\x00", "https://doi.org/10.1234/abc.def"),
        ("http://10.17605/OSF.IO/ABCDE", "https://doi.org/10.17605/OSF.IO/ABCDE"),
        ("http://doi.org/https://doi.org/10.1234/xyz.12", "https://doi.org/10.1234/xyz.12"),
        (
            "https://archive.example.org/https://example.org/path",
            "https://archive.example.org/https://example.org/path",
        ),
        ("https://example.org/a%2Db%2Ec%26d", "https://example.org/a-b.c%26d"),
        ("mailto:someone@example.org", None),
        ("https://a.co", None),
    ],
)
def test_an_annotation_target_is_cleaned_before_use(uri, expected):
    assert clean_target(uri) == expected


def test_a_repair_takes_the_cleaned_target():
    links = [_link("https://doi.org/10.1234/abc.dcf")]
    assert repair_links(links, ["https://doi.org/10.1234/abc.def\x00"], _not_refs) == 1
    assert links[0].url == "https://doi.org/10.1234/abc.def"


@pytest.mark.parametrize(
    ("printed", "target"),
    [
        # two characters more is no misreading
        ("https://doi.org/10.1234/jx.2025-0125", "https://doi.org/10.1234/jx.2025-0125pt"),
        # an encoded target is printed otherwise
        (
            "https://doi.org/10.1002/(SICI)1098-240X(199908)22:4<334::AID-NUR9>3.0.CO;2-G",
            "https://doi.org/10.1002/(SICI)1098-240X(199908)22:4%3C334::AID-NUR9%3E3.0.CO;2-G",
        ),
    ],
)
def test_no_repair_to_a_longer_or_encoded_target(printed, target):
    links = [_link(printed)]
    assert repair_links(links, [target], _not_refs) == 0


def test_add_furniture_links_deduplicates_skips_body_and_ignores_bare_dois():
    contents = PaperContents(
        sections=[],
        sentences=[],
        tables=[],
        sections_text={},
        links=[
            PaperURLLink(
                url="https://example.org/already-in-body",
                section_id=1,
                paragraph_id=1,
                text_id=1,
            )
        ],
        detected_headers=[
            "www.impactjournals.com/oncotarget/ Oncotarget, Vol. 6",
            "www.impactjournals.com/oncotarget 15640 Oncotarget",
            "www.impactjournals.com/oncotarget 15641 Oncotarget",
            "See https://example.org/already-in-body",
            "DOI: 10.1234/bare.header.doi",
        ],
        detected_footers=[
            "Licensed under (http://creativecommons.org/ licenses/by-nc-sa/4.0/)",
            "https://doi.org/10.9758/cpn.2019.17.1.93 pISSN 1738-1088",
            "Available at journals.sagepub.com/home/pss",
        ],
        pdf_uri_links=[
            {"uri": "https://journals.sagepub.com/home/pss"},
        ],
    )

    added = add_furniture_links(contents)
    assert added == 4
    furn = [link for link in contents.links if link.where == "furniture"]
    assert [link.url for link in furn] == [
        "www.impactjournals.com/oncotarget/",
        "http://creativecommons.org/licenses/by-nc-sa/4.0/",
        "https://doi.org/10.9758/cpn.2019.17.1.93",
        "https://journals.sagepub.com/home/pss",
    ]
    assert all(link.text_id is None and link.table_id is None for link in furn)
    # Idempotent on repeat call.
    assert add_furniture_links(contents) == 0


@pytest.mark.parametrize("in_body", [False, True])
def test_header_links_remain_unique_after_ocr_repair(in_body):
    target = "https://BioRender.com/ra0oidx"
    contents = PaperContents(
        sections=[],
        sentences=[],
        tables=[],
        sections_text={},
        links=[_link(target)] if in_body else [],
        detected_headers=["https://BioRender.com/raOoidx", "https://BioRender.com/ra0oidy"],
        pdf_uri_links=[{"uri": None}, {"uri": target}],
    )
    assert add_furniture_links(contents) == (0 if in_body else 1)
    assert add_furniture_links(contents) == 0
    assert [(link.url, link.where) for link in contents.links] == [
        (target, None if in_body else "furniture")
    ]

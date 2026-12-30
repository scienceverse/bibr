"""find_text_links: the links printed in running text — URLs with a scheme,
URLs printed without one, and bare DOIs."""

import pytest

from bibr.utils.text import find_text_links, join_link_across_sentences


def _found(text, **kwargs):
    return [(link.url, link.link_text) for link in find_text_links(text, **kwargs)]


@pytest.mark.parametrize(
    "first,second",
    [
        ("https://example.net/folder/", "https://doi.org/10.4321/abcd"),
        ("http://example.org/study/", "www.example.net/data"),
        ("https://example.org/data-", "https://archives.example.com/results"),
    ],
)
def test_adjacent_urls_stay_separate_even_after_a_wrap_character(first, second):
    text = first + " " + second
    assert [link.url for link in find_text_links(text)] == [first, second]
    assert join_link_across_sentences(first, find_text_links(first)[0], second) is None


@pytest.mark.parametrize(
    "address",
    [
        "https://example.org/source;origin=https://example.com/a;rev=B;path=/src;branch=main",
        "https://web.archive.org/web/20250111012345/ https://example.com/data",
        "https://example.org/redirect?url= https://example.com/datasets",
    ],
)
def test_nested_addresses_have_a_single_outer_span(address):
    (link,) = find_text_links(address + ".")
    assert link.url == address.replace(" ", "")
    assert (link.start, link.end) == (0, len(address))


@pytest.mark.parametrize(
    "target", ["https://data.example.org/asset", "https://doi.org/10.4321/test"]
)
def test_a_formatter_can_prepend_the_doi_resolver_to_an_absolute_url(target):
    shown = "https://dx.doi.org/" + target
    text = "See " + shown + "."
    (link,) = find_text_links(text)
    assert link.url == target
    assert link.link_text == text[link.start : link.end] == shown


@pytest.mark.parametrize(
    "text,expected",
    [
        # a repository host papers print without a scheme
        ("Materials are at osf.io/s6bjp.", [("https://osf.io/s6bjp", "osf.io/s6bjp")]),
        (
            "Code: github.com/org/repo_name (v1.2).",
            [("https://github.com/org/repo_name", "github.com/org/repo_name")],
        ),
        # a subdomain of one
        (
            "See gist.github.com/user/abc123, last updated in May.",
            [("https://gist.github.com/user/abc123", "gist.github.com/user/abc123")],
        ),
        # any host under a common top-level domain, with a path
        (
            "Browse amigo.geneontology.org/amigo for terms.",
            [("https://amigo.geneontology.org/amigo", "amigo.geneontology.org/amigo")],
        ),
        (
            "the survey (data.example.edu/files/wave2) was",
            [("https://data.example.edu/files/wave2", "data.example.edu/files/wave2")],
        ),
        # the query string belongs to it, the sentence's full stop does not
        (
            "see osf.io/abc12/files/x.csv?view_only=123abc.",
            [
                (
                    "https://osf.io/abc12/files/x.csv?view_only=123abc",
                    "osf.io/abc12/files/x.csv?view_only=123abc",
                )
            ],
        ),
        # a DOI behind the resolver's host stays one link
        (
            "doi.org/10.1234/abc.def",
            [("https://doi.org/10.1234/abc.def", "doi.org/10.1234/abc.def")],
        ),
    ],
)
def test_url_printed_without_a_scheme(text, expected):
    assert _found(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        # abbreviations and slashed alternatives
        "e.g., this and i.e./or that",
        "U.S./Canada and Ph.D./M.D.",
        "Smith.Jones/2020 and et al./2019",
        # file names and paths
        "stored in data.csv/raw and results.json/x",
        "run analysis.py/main, see README.md/usage",
        "the module at src/utils.com/x",
        # numbers
        "version 1.2.3/4 of R, and 3.10/2",
        "p = 0.05/2 and 10.5/3",
        # an email address
        "contact a.b@osf.io/x or jane@uni.edu/staff",
        # a top-level domain that is also a word or a statistic
        "with beta.se/sd ratios",
        # a host with no path, unless papers name it as where they deposit things
        "test.org/",
        "visit example.org before",
        "email info@aspredicted.org or",
        "resolved through doi.org and hdl.handle.net then",
    ],
)
def test_not_a_link(text):
    assert _found(text) == []


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "deposited (doi:10.6084/m9.figshare.1234567).",
            [("https://doi.org/10.6084/m9.figshare.1234567", "10.6084/m9.figshare.1234567")],
        ),
        (
            "(DOI: 10.15154/z563-zd24)",
            [("https://doi.org/10.15154/z563-zd24", "10.15154/z563-zd24")],
        ),
        (
            "available at 10.5281/zenodo.7654321.",
            [("https://doi.org/10.5281/zenodo.7654321", "10.5281/zenodo.7654321")],
        ),
        # balanced parentheses belong to the DOI
        (
            "doi: 10.1016/S0140-6736(16)00427-X.",
            [("https://doi.org/10.1016/S0140-6736(16)00427-X", "10.1016/S0140-6736(16)00427-X")],
        ),
        # a typeset hyphen is read as "-"; link_text keeps what is printed
        (
            "see doi:10.15154/z563‐zd24 for the data",
            [("https://doi.org/10.15154/z563-zd24", "10.15154/z563‐zd24")],
        ),
        # a slash after the DOI separates it from the next word
        (
            "see 10.5281/zenodo.123/ and",
            [("https://doi.org/10.5281/zenodo.123", "10.5281/zenodo.123")],
        ),
        # a funder's DOI is a number and ends with it
        (
            "funded by MICIU/AEI/10.13039/501100011033/FEDER, UE",
            [("https://doi.org/10.13039/501100011033", "10.13039/501100011033")],
        ),
    ],
)
def test_bare_doi(text, expected):
    assert _found(text) == expected


def test_doi_url_is_one_link():
    # The DOI inside a doi.org URL is not found a second time.
    text = "available at https://doi.org/10.5281/zenodo.7654321 and"
    assert _found(text) == [("https://doi.org/10.5281/zenodo.7654321", None)]


@pytest.mark.parametrize(
    "text,expected",
    [
        # two URLs printed with no space between them
        (
            "see https://github.com/a/b):https://doi.org/10.5281/zenodo.1234567.",
            ["https://github.com/a/b", "https://doi.org/10.5281/zenodo.1234567"],
        ),
        # a scheme after "/" or "=" is part of the first URL
        (
            "https://web.archive.org/web/2020/https://example.org/a",
            ["https://web.archive.org/web/2020/https://example.org/a"],
        ),
        (
            "https://example.org/go?url=https://osf.io/abcde",
            ["https://example.org/go?url=https://osf.io/abcde"],
        ),
    ],
)
def test_glued_urls(text, expected):
    assert [link.url for link in find_text_links(text)] == expected
    assert [link.url for link in find_text_links(text, bare=False)] == expected


def test_tail_of_a_wrapped_url_is_not_a_second_link():
    # The line wrap left a space inside the URL; what follows is its remainder,
    # joined back on, and not a second link.
    text = "https://www.example.com/long- part.org/rest was cut"
    assert [link.url for link in find_text_links(text)] == [
        "https://www.example.com/long-part.org/rest"
    ]


def test_links_come_in_reading_order_with_their_span():
    text = "Data: osf.io/s6bjp, code: https://github.com/a/b, archive: doi:10.5281/zenodo.99."
    links = find_text_links(text)
    assert [link.url for link in links] == [
        "https://osf.io/s6bjp",
        "https://github.com/a/b",
        "https://doi.org/10.5281/zenodo.99",
    ]
    assert [text[link.start : link.end] for link in links] == [
        "osf.io/s6bjp",
        "https://github.com/a/b",
        "10.5281/zenodo.99",
    ]


def test_bare_false_keeps_only_urls_written_in_full():
    text = "Smith J. A paper. doi:10.1234/abc.5678. github.com/a/b. https://example.org/x"
    assert _found(text, bare=False) == [("https://example.org/x", None)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("see https://www.omim. org/entry/123. For", ["https://www.omim.org/entry/123"]),
        ("at www.xenbase. org).", ["www.xenbase.org"]),
        ("visit http://www.ncbi. nlm.nih.gov/geo/ now", ["http://www.ncbi.nlm.nih.gov/geo/"]),
        ("see https://scikit-learn.\norg/stable/ and", ["https://scikit-learn.org/stable/"]),
        # A full host, a path, or a next word that is not a lower-case domain stays apart.
        ("at www.example.org. Then we", ["www.example.org"]),
        ("at https://doi.org/10.1/x. org", ["https://doi.org/10.1/x"]),
        ("see https://blog. Org was", ["https://blog"]),
    ],
)
def test_a_host_cut_after_a_dot_at_a_line_wrap_is_joined(text, expected):
    assert [link.url for link in find_text_links(text)] == expected


def test_a_citation_number_glued_after_a_link_is_not_part_of_it():
    text = "CTD (http://ctdbase.org/)40, SEA (http://sea.bkslab.org/)42 and PostGIS https://postgis.net/[37]"
    assert [link.url for link in find_text_links(text)] == [
        "http://ctdbase.org/",
        "http://sea.bkslab.org/",
        "https://postgis.net/",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Broken at a character no URL ends on.
        (
            "(GHE): https://whoequity- heat-1.share.connect.posit.cloud/ and",
            ["https://whoequity-heat-1.share.connect.posit.cloud/"],
        ),
        (
            "website: https://www.drv.de/BayernSued/DE/Ueber- Uns/FER/FER_node.html and",
            ["https://www.drv.de/BayernSued/DE/Ueber-Uns/FER/FER_node.html"],
        ),
        (
            "https://github.com/xulinfan/w2v_ lb_long_transformer.",
            ["https://github.com/xulinfan/w2v_lb_long_transformer"],
        ),
        (
            "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc= GSE274147 was",
            ["https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE274147"],
        ),
        # Broken after "/", with an id on the next line.
        (
            "Created in BioRender. Pringle, K. (2026) https://BioRender.com/ m3o0ecx.",
            ["https://BioRender.com/m3o0ecx"],
        ),
        ("https://osf.io/ x7k2p/ and", ["https://osf.io/x7k2p/"]),
        # A doi.org link broken after a dot.
        (
            "Cell. https://doi.org/10.1016/j.cell. 2024.01.001",
            ["https://doi.org/10.1016/j.cell.2024.01.001"],
        ),
        (
            "https://doi.org/10. 1016/j.cell.2024.01.001 next",
            ["https://doi.org/10.1016/j.cell.2024.01.001"],
        ),
        ("Hepatology. https://doi.org/10.1002/hep. 31234.", ["https://doi.org/10.1002/hep.31234"]),
        (
            "Vision Res. https://doi.org/10.1016/j. visres.2006.11.002",
            ["https://doi.org/10.1016/j.visres.2006.11.002"],
        ),
        (
            "data: https://doi.org/10.23668/ psycharchives.13063.",
            ["https://doi.org/10.23668/psycharchives.13063"],
        ),
        # A path cut after a dot, a file name, an ORCID iD, a licence version.
        (
            "under https://creativecommons.org/licenses/by/4. 0/ licence",
            ["https://creativecommons.org/licenses/by/4.0/"],
        ),
        (
            "http://creativecommons.org/licenses/by/ 4.0/ applies",
            ["http://creativecommons.org/licenses/by/4.0/"],
        ),
        (
            "https://www.biorxiv.org/content/10.1101/2025.10.22. 683911v1 posted",
            ["https://www.biorxiv.org/content/10.1101/2025.10.22.683911v1"],
        ),
        ("https://example.org/FER_node. html and", ["https://example.org/FER_node.html"]),
        (
            "https://dhsprogram.com/pubs/pdf/FR382/ FR382.pdf.",
            ["https://dhsprogram.com/pubs/pdf/FR382/FR382.pdf"],
        ),
        (
            "ORCID https://orcid.org/ 0000-0002-8307-6224 and",
            ["https://orcid.org/0000-0002-8307-6224"],
        ),
        # A host cut after a dot.
        ("https://ustat. mur.gov.it/ data", ["https://ustat.mur.gov.it/"]),
        ("https://nc3rs.org. uk/ guidelines", ["https://nc3rs.org.uk/"]),
        ("https://www. R-project.org/ was", ["https://www.R-project.org/"]),
        ("using Praat (https://praat. org).", ["https://praat.org"]),
        # The next word of prose stays apart.
        ("see https://doi.org/10.1016/j.cell. 2024 was a year", ["https://doi.org/10.1016/j.cell"]),
        ("(2026) https://BioRender.com/ for details.", ["https://BioRender.com/"]),
        ("https://example.org/ 2024 survey", ["https://example.org/"]),
        ("https://example.org/ COVID-19 data", ["https://example.org/"]),
        ("A link https://example.org/page. Then text.", ["https://example.org/page"]),
        ("data at https://osf.io/abc12/. 2 studies", ["https://osf.io/abc12/"]),
        (
            "licence https://creativecommons.org/licenses/by/4.0/. 10.1371/journal.pone.0346835.g001",
            [
                "https://creativecommons.org/licenses/by/4.0/",
                "https://doi.org/10.1371/journal.pone.0346835.g001",
            ],
        ),
        ("https://orcid.org/ 2024 cohort", ["https://orcid.org/"]),
        ("see https://www.example.org. In 2020 we", ["https://www.example.org"]),
    ],
)
def test_a_url_a_line_wrap_cut_is_joined_with_its_rest(text, expected):
    assert [link.url for link in find_text_links(text)] == expected


def test_a_joined_url_spans_both_lines():
    text = "see https://BioRender.com/ m3o0ecx. Next"
    (link,) = find_text_links(text)
    assert text[link.start : link.end] == "https://BioRender.com/ m3o0ecx"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Data at https://b\u200bet\u200ba.u\u200bkdataservice.ac.uk/x?id=9 here.",
            [("https://beta.ukdataservice.ac.uk/x?id=9", None)],
        ),
        ("www\u200b.example\u200b.de/Path", [("www.example.de/Path", None)]),
        ("at osf\u200b.io/ab\u00adcd1.", [("https://osf.io/abcd1", "osf.io/abcd1")]),
    ],
)
def test_a_url_is_read_past_its_invisible_characters(text, expected):
    assert _found(text) == expected


def test_a_link_read_past_invisible_characters_keeps_its_span_in_the_text():
    text = "See https://ex\u200bample.org/a\u200b and"
    (link,) = find_text_links(text)
    assert text[link.start : link.end] == "https://ex\u200bample.org/a"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "funded by MICIU/AEI/10.13039/ 501100011033/FEDER, UE",
            [("https://doi.org/10.13039/501100011033", "10.13039/ 501100011033")],
        ),
        (
            "doi: 10.1037/ xge0000123 here",
            [("https://doi.org/10.1037/xge0000123", "10.1037/ xge0000123")],
        ),
        (
            "see 10.1016/ j.cell.2024.01.001.",
            [("https://doi.org/10.1016/j.cell.2024.01.001", "10.1016/ j.cell.2024.01.001")],
        ),
        ("in 10.1037/ the end", []),
        ("prefix 10.13039/ funded by", []),
    ],
)
def test_a_bare_doi_a_line_wrap_cut_after_its_prefix_is_joined(text, expected):
    assert _found(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Preregistered at aspredicted.org (#1234).",
            [("https://aspredicted.org", "aspredicted.org")],
        ),
        ("Registered at AsPredicted.org. Then", [("https://aspredicted.org", "AsPredicted.org")]),
        ("on the OSF (osf.io).", [("https://osf.io", "osf.io")]),
        (
            "at aspredicted.org/abc.pdf",
            [("https://aspredicted.org/abc.pdf", "aspredicted.org/abc.pdf")],
        ),
    ],
)
def test_a_known_deposit_host_is_a_link_without_a_path(text, expected):
    assert _found(text) == expected
    assert _found(text, bare=False) == []


def test_bare_institution_domains_in_prose_keep_printed_offsets():
    text = "Registered at db.agency.gov and stored at data.uni.ac.uk."
    links = find_text_links(text)
    assert [link.url for link in links] == ["https://db.agency.gov", "https://data.uni.ac.uk"]
    assert [text[link.start : link.end] for link in links] == ["db.agency.gov", "data.uni.ac.uk"]
    assert not find_text_links(text, bare=False)
    assert not find_text_links("a@lab.uni.edu, user@dept.ac.uk, file.gov.txt, edu.py")


def test_access_date_is_outside_the_link_but_a_doi_year_is_part_of_it():
    text = "URL https://example.org/data/(2021 年 2 月)."
    (link,) = find_text_links(text)
    assert text[link.start : link.end] == link.url == "https://example.org/data/"
    assert _found("https://doi.org/10.1000/(2021)ABC") == [
        ("https://doi.org/10.1000/(2021)ABC", None)
    ]


def test_a_wrapped_query_value_with_a_plus_is_joined():
    assert _found("see https://example.org/page/Comprehensive+ File+And+Panel now") == [
        ("https://example.org/page/Comprehensive+File+And+Panel", None)
    ]


@pytest.mark.parametrize(
    ("sentence", "next_sentence", "expected"),
    [
        (
            "Data are at https://doi.org/10.6084/m9.figshare.",
            "32196165 and more.",
            ("https://doi.org/10.6084/m9.figshare.32196165", 8),
        ),
        (
            "Data are at https://doi.org/10.6084/m9.figshare.",
            "\u200b3219\u200b6165 and more.",
            ("https://doi.org/10.6084/m9.figshare.32196165", 10),
        ),
        ("Code: https://github.com/org/repo.", "The results show.", None),
        ("Code: https://github.com/org/repo.", "2024 was a year.", None),
        ("See https://example.org/data and then.", "m3o0ecx x", None),
        ("See osf.io/abc.", "m3o0ecx x", None),
    ],
)
def test_a_url_the_sentence_splitter_cut_is_joined_with_its_rest(sentence, next_sentence, expected):
    link = find_text_links(sentence)[-1]
    assert join_link_across_sentences(sentence, link, next_sentence) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("see htt ps://o sf.io/s28n7 now", [("https://osf.io/s28n7", None)]),
        (
            "See h tt​​ps:/​​/www.example.org/abc here",
            [("https://www.example.org/abc", None)],
        ),
        ("at https ://x.org/a now", [("https://x.org/a", None)]),
        # a host cut before its first dot goes on in the next token
        (
            "at https://whoe quity-heat-1.share.connect.posit.cloud/ app",
            [("https://whoequity-heat-1.share.connect.posit.cloud/", None)],
        ),
        ("on http://localhost and then", [("http://localhost", None)]),
        ("go to https://foo bar.", [("https://foo", None)]),
        ("the http protocol: / / x", []),
    ],
)
def test_a_scheme_or_host_the_text_layer_spaced_apart_is_read_whole(text, expected):
    assert _found(text) == expected


def test_a_spaced_scheme_link_spans_its_printed_form():
    text = "see htt ps://o sf.io/s28n7 now"
    (link,) = find_text_links(text)
    assert text[link.start : link.end] == "htt ps://o sf.io/s28n7"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "https://osf.io/ab12c/?view_only=0123456789abcdef0123 456789abcdef and",
            "https://osf.io/ab12c/?view_only=0123456789abcdef0123456789abcdef",
        ),
        (
            "https://osf.io/ab12c/?view_only=0123456789abcdef0123 cafe and",
            "https://osf.io/ab12c/?view_only=0123456789abcdef0123",
        ),
        (
            "https://osf.io/ab12c/?view_only=0123456789abcdef0123456789abcdef cafe0 and",
            "https://osf.io/ab12c/?view_only=0123456789abcdef0123456789abcdef",
        ),
    ],
)
def test_an_osf_view_only_key_a_line_wrap_cut_is_joined(text, expected):
    assert [url for url, _ in _found(text)] == [expected]


def test_biorender_is_a_link_only_to_a_figure():
    # A figure's credit names the program it was drawn with; a figure deposited
    # there has a path of its own.
    assert _found("Created with BioRender.com.") == []
    assert _found("Created with Biorender.com") == []
    assert _found("Created in BioRender.com/m3o0ecx.") == [
        ("https://BioRender.com/m3o0ecx", "BioRender.com/m3o0ecx")
    ]
    assert _found("(https://biorender.com)") == [("https://biorender.com", None)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "data (https://cseweb.ucsd.edu/∼jmcauley/datasets/amazon_ v2/)(17). Next",
            "https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/",
        ),
        ("data (https://example.org/x/v2/)(17). Next", "https://example.org/x/v2/"),
        (
            "see https://en.wikipedia.org/wiki/Foo_(bar) now",
            "https://en.wikipedia.org/wiki/Foo_(bar)",
        ),
        ("at https://example.org/～user/ now", "https://example.org/~user/"),
    ],
)
def test_a_link_ends_at_the_bracket_it_was_printed_in(text, expected):
    assert [url for url, _ in _found(text)] == [expected]


@pytest.mark.parametrize("space", [" ", " ", " "])
def test_a_wrap_joined_by_another_space_is_joined_too(space):
    assert [
        url for url, _ in _found(f"at https://doi.org/10.{space}1002/adfm.202402356. 7. Li")
    ] == ["https://doi.org/10.1002/adfm.202402356"]
    assert [url for url, _ in _found(f"at https://doi.{space}org/10.1002/advs.202402582. 4.")] == [
        "https://doi.org/10.1002/advs.202402582"
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "the https://doi.org/10.5281/zeno do.18464089. The authors",
            "https://doi.org/10.5281/zenodo.18464089",
        ),
        (
            "see https://doi.org/10.6084/m9.fig share.32196165 now",
            "https://doi.org/10.6084/m9.figshare.32196165",
        ),
        ("at https://doi.org/10.5281/zenodo.123 do.18 x", "https://doi.org/10.5281/zenodo.123"),
        (
            "values; https://datadryad.org/stash/dataset/doi: 10.5061/dryad.jp5382v; described",
            "https://datadryad.org/stash/dataset/doi:10.5061/dryad.jp5382v",
        ),
        ("see https://x.org/a doi: the", "https://x.org/a"),
    ],
)
def test_a_repository_doi_or_a_doi_after_doi_colon_a_wrap_cut_is_joined(text, expected):
    assert [url for url, _ in _found(text)] == [expected]


def test_clinicaltrials_gov_alone_is_not_a_link():
    # Its name points to the registry, not the trial: the NCT number does.
    assert _found("registered at ClinicalTrials.gov (NCT01234567).") == []


@pytest.mark.parametrize(
    ("sentence", "next_sentence", "expected"),
    [
        (
            "Leishmaniasis 2023. https://www.",
            "who.int/news-room/x/ accessed on",
            ("https://www.who.int/news-room/x/", 20),
        ),
        (
            "Leishmaniasis 2023. https://www.who.",
            "int/news-room/x/ accessed",
            ("https://www.who.int/news-room/x/", 16),
        ),
        ("See https://www.example.org.", "In 2020 we", None),
        ("See https://www.", "The end", None),
    ],
)
def test_a_host_the_sentence_splitter_cut_is_joined_with_its_rest(
    sentence, next_sentence, expected
):
    link = find_text_links(sentence)[-1]
    assert join_link_across_sentences(sentence, link, next_sentence) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("data at https://osf.io/abc12. R was used", "https://osf.io/abc12"),
        ("data at https://osf.io/abc12. PDF files", "https://osf.io/abc12"),
        (
            "see https://doi.org/10.1037/xge0001234. 2.2 Participants",
            "https://doi.org/10.1037/xge0001234",
        ),
        ("at https://x.org/data/ and/or more", "https://x.org/data/"),
        ("https://x.org/data/ n=200 people", "https://x.org/data/"),
        ("https://x.org/data/ 500000 rows", "https://x.org/data/"),
        ("https://doi.org/10.5281/zenodo.123. 4567 more", "https://doi.org/10.5281/zenodo.123"),
        ("https://x.org/a/ 31234567 x", "https://x.org/a/31234567"),
    ],
)
def test_the_next_sentence_or_words_are_not_joined_to_a_link(text, expected):
    assert [url for url, _ in _found(text)] == [expected]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "気象庁〈https://www.data.jma.go.jp/risk/obsdl/〉．",
            ["https://www.data.jma.go.jp/risk/obsdl/"],
        ),
        (
            "参照〈http://lib.ruralnet.or.jp/cgi-bin/ruraldetail2.php?DSP=a〉。",
            ["http://lib.ruralnet.or.jp/cgi-bin/ruraldetail2.php?DSP=a"],
        ),
        (
            "Downloaded from www.AnnFamMed.org.Copyright © 2024",
            ["www.AnnFamMed.org"],
        ),
        (
            "Available at https://example.org.uk/data for review.",
            ["https://example.org.uk/data"],
        ),
    ],
)
def test_cjk_trailing_punctuation_and_glued_host_prose_are_trimmed(text, expected):
    assert [url for url, _ in _found(text)] == expected


def test_own_bare_doi_and_sub_doi_filtered_from_export_links():
    from types import SimpleNamespace

    from bibr.export.json_export import _is_own_bare_doi_link

    own = "10.1371/journal.pone.0130688"
    bare_own = SimpleNamespace(
        completed=True,
        link_text="10.1371/journal.pone.0130688",
        url="https://doi.org/10.1371/journal.pone.0130688",
    )
    bare_fig = SimpleNamespace(
        completed=True,
        link_text="10.1371/journal.pone.0130688.g004",
        url="https://doi.org/10.1371/journal.pone.0130688.g004",
    )
    explicit_own = SimpleNamespace(
        completed=False,
        link_text=None,
        url="https://doi.org/10.1371/journal.pone.0130688",
    )
    external_data = SimpleNamespace(
        completed=True,
        link_text="10.6084/m9.figshare.1234",
        url="https://doi.org/10.6084/m9.figshare.1234",
    )
    sub_fig = SimpleNamespace(
        completed=True,
        link_text="10.1371/journal.pone.0130688/fig-2",
        url="https://doi.org/10.1371/journal.pone.0130688/fig-2",
    )
    other_sub = SimpleNamespace(
        completed=True,
        link_text="10.1371/journal.pone.0130688/related-work",
        url="https://doi.org/10.1371/journal.pone.0130688/related-work",
    )
    assert _is_own_bare_doi_link(bare_own, own) is True
    assert _is_own_bare_doi_link(bare_fig, own) is True
    assert _is_own_bare_doi_link(sub_fig, own) is True
    assert _is_own_bare_doi_link(other_sub, own) is False
    assert _is_own_bare_doi_link(explicit_own, own) is False
    assert _is_own_bare_doi_link(external_data, own) is False


def test_furniture_boilerplate_filtered_from_text_but_kept_in_url_list():
    from bibr.export.json_export import _export_paper_payload
    from bibr.models import PaperMetadata
    from bibr.paper import Paper
    from bibr.paper_contents import (
        CanonicalSection,
        PaperContents,
        PaperSection,
        PaperSentence,
        PaperURLLink,
    )
    from tests.export.conftest import _input_file

    own_doi = "10.1234/example.2026.100"
    own_url = f"https://doi.org/{own_doi}"
    cc_url = "https://creativecommons.org/licenses/by/4.0/"
    repo_url = "https://github.com/org/repo"

    sections = [
        PaperSection(1, "Title", 1, 0, CanonicalSection.TITLE),
        PaperSection(2, "Copyright", 1, 0, CanonicalSection.UNKNOWN),
        PaperSection(3, "Methods", 1, 0, CanonicalSection.METHODS),
        PaperSection(4, "Footnote", 1, 0, CanonicalSection.UNKNOWN, synthetic_kind="footnote"),
    ]
    title_with_tail = f"Study of Frogs © 2026 The Author(s). {cc_url}"
    banner = f"Published online: {own_url} © 2026 The Author(s)"
    cc_line = f"This is an open access article distributed under {cc_url}."
    fn_doi = own_url
    prose = f"Code is at {repo_url}."

    sentences = [
        PaperSentence(text_id=1, text=title_with_tail, page_number=1, paragraph_id=1, section_id=1),
        PaperSentence(text_id=2, text=banner, page_number=1, paragraph_id=1, section_id=2),
        PaperSentence(text_id=3, text=cc_line, page_number=1, paragraph_id=1, section_id=2),
        PaperSentence(text_id=4, text=fn_doi, page_number=1, paragraph_id=1, section_id=4),
        PaperSentence(text_id=5, text=prose, page_number=1, paragraph_id=2, section_id=3),
    ]
    links = [
        PaperURLLink(
            url=cc_url,
            section_id=1,
            paragraph_id=1,
            text_id=1,
            start=title_with_tail.index(cc_url),
            end=len(title_with_tail),
        ),
        PaperURLLink(
            url=own_url,
            section_id=2,
            paragraph_id=1,
            text_id=2,
            start=banner.index(own_url),
            end=banner.index(own_url) + len(own_url),
        ),
        PaperURLLink(
            url=cc_url,
            section_id=2,
            paragraph_id=1,
            text_id=3,
            start=cc_line.index(cc_url),
            end=cc_line.index(cc_url) + len(cc_url),
        ),
        PaperURLLink(
            url=own_url,
            section_id=4,
            paragraph_id=1,
            text_id=4,
            start=0,
            end=len(own_url),
        ),
        PaperURLLink(
            url=repo_url,
            section_id=3,
            paragraph_id=2,
            text_id=5,
            start=prose.index(repo_url),
            end=prose.index(repo_url) + len(repo_url),
        ),
    ]
    contents = PaperContents(
        sentences=sentences,
        sections=sections,
        sections_text={1: title_with_tail, 2: banner + " " + cc_line, 3: prose, 4: fn_doi},
        links=links,
        tables=[],
    )
    paper = Paper(
        input_file=_input_file(),
        contents=contents,
        metadata=PaperMetadata(doi=own_doi, title="Study of Frogs"),
    )
    payload = _export_paper_payload(paper)

    exported_texts = [item["text"] for item in payload["text"]]
    assert exported_texts == ["Study of Frogs", prose]
    prose_tid = next(item["text_id"] for item in payload["text"] if item["text"] == prose)

    url_rows = {(u["href"], u["where"], u["text_id"]) for u in payload["url"]}
    assert (own_url, "furniture", None) in url_rows
    assert (cc_url, "furniture", None) in url_rows
    assert (repo_url, "body", prose_tid) in url_rows
    assert all(u["where"] == "furniture" or u["text_id"] == prose_tid for u in payload["url"])


def test_unpositioned_links_and_declarations_research_urls_survive_furniture_filtering():
    from bibr.export.json_export import _export_paper_payload
    from bibr.models import PaperMetadata
    from bibr.paper import Paper
    from bibr.paper_contents import (
        CanonicalSection,
        PaperContents,
        PaperSection,
        PaperSentence,
        PaperURLLink,
    )
    from tests.export.conftest import _input_file

    repo_url = "https://github.com/org/repo"
    zenodo_url = "https://zenodo.org/records/1234"
    cc_url = "https://creativecommons.org/licenses/by/4.0/"

    methods_txt = f"Data available at {repo_url} © 2026 The Authors. {cc_url}"
    decl_data = f"© 2026 The Authors. Availability of data: {zenodo_url}."
    decl_cc = f"This is an open access article distributed under {cc_url}."

    sections = [
        PaperSection(1, "Methods", 1, 0, CanonicalSection.METHODS),
        PaperSection(2, "Declarations", 1, 0, CanonicalSection.UNKNOWN),
    ]
    sentences = [
        PaperSentence(text_id=1, text=methods_txt, page_number=1, paragraph_id=1, section_id=1),
        PaperSentence(text_id=2, text=decl_data, page_number=2, paragraph_id=2, section_id=2),
        PaperSentence(text_id=3, text=decl_cc, page_number=2, paragraph_id=3, section_id=2),
    ]
    links = [
        # Unpositioned links (start=None, end=None), e.g. from HTML/JATS/DOCX parsers.
        PaperURLLink(url=repo_url, section_id=1, paragraph_id=1, text_id=1),
        PaperURLLink(url=cc_url, section_id=1, paragraph_id=1, text_id=1),
        PaperURLLink(url=zenodo_url, section_id=2, paragraph_id=2, text_id=2),
        PaperURLLink(url=cc_url, section_id=2, paragraph_id=3, text_id=3),
    ]
    contents = PaperContents(
        sentences=sentences,
        sections=sections,
        sections_text={1: methods_txt, 2: decl_data + " " + decl_cc},
        links=links,
        tables=[],
    )
    paper = Paper(
        input_file=_input_file(),
        contents=contents,
        metadata=PaperMetadata(doi="10.1234/example.2026.200", title="Test Paper"),
    )
    payload = _export_paper_payload(paper)

    exported_texts = [item["text"] for item in payload["text"]]
    assert exported_texts == [f"Data available at {repo_url}", decl_data]
    methods_tid = next(item["text_id"] for item in payload["text"] if repo_url in item["text"])
    decl_tid = next(item["text_id"] for item in payload["text"] if zenodo_url in item["text"])

    url_rows = {(u["href"], u["where"], u["text_id"]) for u in payload["url"]}
    assert (repo_url, "body", methods_tid) in url_rows
    assert (zenodo_url, "body", decl_tid) in url_rows
    assert (cc_url, "furniture", None) in url_rows


def test_copyright_tail_stripping_preserves_substantive_suffix_and_repo_urls():
    from bibr.export.json_export import (
        _export_paper_payload,
        _strip_trailing_copyright_license_tail,
    )
    from bibr.models import PaperMetadata
    from bibr.paper import Paper
    from bibr.paper_contents import (
        CanonicalSection,
        PaperContents,
        PaperSection,
        PaperSentence,
        PaperURLLink,
    )
    from tests.export.conftest import _input_file

    cc_url = "https://creativecommons.org/licenses/by/4.0/"
    zenodo_url = "https://zenodo.org/records/1234"
    custom_url = "https://custom-archive.org/dataset-1"

    mixed_stmt = (
        f"Study materials © 2024 Authors. Data are available at {zenodo_url} under {cc_url}"
    )
    custom_stmt = f"Study materials © 2024 Authors. Dataset at {custom_url} under {cc_url}"
    assert _strip_trailing_copyright_license_tail(mixed_stmt) == mixed_stmt
    assert _strip_trailing_copyright_license_tail(custom_stmt) == custom_stmt

    contents = PaperContents(
        sentences=[
            PaperSentence(text_id=1, text=mixed_stmt, page_number=1, paragraph_id=1, section_id=1),
        ],
        sections=[PaperSection(1, "Methods", 1, 0, CanonicalSection.METHODS)],
        sections_text={1: mixed_stmt},
        links=[
            PaperURLLink(url=zenodo_url, section_id=1, paragraph_id=1, text_id=1),
            PaperURLLink(url=cc_url, section_id=1, paragraph_id=1, text_id=1),
        ],
        tables=[],
    )
    paper = Paper(
        input_file=_input_file(),
        contents=contents,
        metadata=PaperMetadata(doi="10.1234/example.2026.201", title="Test Paper"),
    )
    payload = _export_paper_payload(paper)

    assert [item["text"] for item in payload["text"]] == [mixed_stmt]
    url_rows = {(u["href"], u["where"], u["text_id"]) for u in payload["url"]}
    assert (zenodo_url, "body", 1) in url_rows


def test_declarations_code_availability_and_case_sensitive_furniture_dedup():
    from bibr.export.json_export import _export_paper_payload
    from bibr.models import PaperMetadata
    from bibr.paper import Paper
    from bibr.paper_contents import (
        CanonicalSection,
        PaperContents,
        PaperSection,
        PaperSentence,
        PaperURLLink,
    )
    from tests.export.conftest import _input_file

    code_url = "https://example.edu/code/"
    case_body = "https://example.org/Repo/ABC?id=CaseOne"
    case_furn = "https://example.org/Repo/abc?id=caseone"

    decl_code = f"© 2026 The Authors. Code availability: {code_url}"
    body_line = f"Supplementary tools are hosted at {case_body}."
    furn_line = f"© 2026 The Authors. Reprints: {case_furn}"

    sections = [
        PaperSection(1, "Declarations", 1, 0, CanonicalSection.UNKNOWN),
        PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS),
        PaperSection(3, "Copyright", 1, 0, CanonicalSection.UNKNOWN),
    ]
    sentences = [
        PaperSentence(text_id=1, text=decl_code, page_number=1, paragraph_id=1, section_id=1),
        PaperSentence(text_id=2, text=body_line, page_number=1, paragraph_id=2, section_id=2),
        PaperSentence(text_id=3, text=furn_line, page_number=1, paragraph_id=3, section_id=3),
    ]
    links = [
        PaperURLLink(url=code_url, section_id=1, paragraph_id=1, text_id=1),
        PaperURLLink(url=case_body, section_id=2, paragraph_id=2, text_id=2),
        PaperURLLink(url=case_furn, section_id=3, paragraph_id=3, text_id=3),
    ]
    contents = PaperContents(
        sentences=sentences,
        sections=sections,
        sections_text={1: decl_code, 2: body_line, 3: furn_line},
        links=links,
        tables=[],
    )
    paper = Paper(
        input_file=_input_file(),
        contents=contents,
        metadata=PaperMetadata(doi="10.1234/example.2026.202", title="Test Paper"),
    )
    payload = _export_paper_payload(paper)

    assert [item["text"] for item in payload["text"]] == [decl_code, body_line]
    url_rows = {(u["href"], u["where"], u["text_id"]) for u in payload["url"]}
    assert (code_url, "body", 1) in url_rows
    assert (case_body, "body", 2) in url_rows
    assert (case_furn, "furniture", None) in url_rows


def test_url_dedup_key_handles_malformed_url_and_declarations_reprints():
    from bibr.export.json_export import _export_paper_payload, _url_dedup_key
    from bibr.models import PaperMetadata
    from bibr.paper import Paper
    from bibr.paper_contents import (
        CanonicalSection,
        PaperContents,
        PaperSection,
        PaperSentence,
        PaperURLLink,
    )
    from tests.export.conftest import _input_file

    malformed = "https://[example.org/"
    assert _url_dedup_key(malformed) == malformed

    reprints_url = "https://www.nature.com/reprints"
    reprints_line = f"Reprints and permissions information is available at {reprints_url}."
    body_line = f"Broken reference URL {malformed}."

    sections = [
        PaperSection(1, "Declarations", 1, 0, CanonicalSection.UNKNOWN),
        PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS),
    ]
    sentences = [
        PaperSentence(text_id=1, text=reprints_line, page_number=1, paragraph_id=1, section_id=1),
        PaperSentence(text_id=2, text=body_line, page_number=1, paragraph_id=2, section_id=2),
    ]
    links = [
        PaperURLLink(url=reprints_url, section_id=1, paragraph_id=1, text_id=1),
        PaperURLLink(url=malformed, section_id=2, paragraph_id=2, text_id=2),
        PaperURLLink(url=malformed, section_id=1, paragraph_id=1, text_id=1),
    ]
    contents = PaperContents(
        sentences=sentences,
        sections=sections,
        sections_text={1: reprints_line, 2: body_line},
        links=links,
        tables=[],
    )
    paper = Paper(
        input_file=_input_file(),
        contents=contents,
        metadata=PaperMetadata(doi="10.1234/example.2026.203", title="Test Paper"),
    )
    payload = _export_paper_payload(paper)

    assert [item["text"] for item in payload["text"]] == [body_line]
    url_rows = {(u["href"], u["where"], u["text_id"]) for u in payload["url"]}
    assert url_rows == {(reprints_url, "furniture", None)}


def test_furniture_boilerplate_and_tail_strip_are_linear_time():
    import time

    from bibr.export.json_export import (
        _is_furniture_boilerplate_sentence,
        _strip_trailing_copyright_license_tail,
    )
    from bibr.paper_contents import CanonicalSection, PaperSection, PaperSentence

    sec = PaperSection(1, "Copyright", 1, 0, CanonicalSection.UNKNOWN)
    adversarial_doi = "https://doi.org/10.1234/a " * 200 + "not-a-doi"
    sent = PaperSentence(
        text_id=1, text=adversarial_doi, page_number=1, paragraph_id=1, section_id=1
    )

    t0 = time.monotonic()
    assert (
        _is_furniture_boilerplate_sentence(sent, sec, is_footnote=False, own_doi="10.1234/a")
        is False
    )
    assert time.monotonic() - t0 < 0.1

    adversarial_copy = "Study title" + " © 2020 " * 5000
    t1 = time.monotonic()
    assert _strip_trailing_copyright_license_tail(adversarial_copy) == adversarial_copy
    assert (
        _strip_trailing_copyright_license_tail(
            "Study title © 2020 " * 10 + "https://creativecommons.org/licenses/by/4.0/"
        )
        == "Study title © 2020 " * 9 + "Study title"
    )
    assert time.monotonic() - t1 < 0.1


def test_sici_doi_url_keeps_angle_bracket_segment():
    sici = "https://doi.org/10.1002/(SICI)1099-0984(199811/12)12:6<411::AID-PER317>3.0.CO;2-C"
    assert [link.url for link in find_text_links(f"See {sici}.")] == [sici]
    # Regular HTML tags after a URL still terminate it cleanly.
    assert [link.url for link in find_text_links("See https://example.org/a<sup>1</sup>")] == [
        "https://example.org/a"
    ]


@pytest.mark.parametrize(
    ("printed", "url"),
    [
        ("https:// archive.example.org/doc", "https://archive.example.org/doc"),
        ("www. data.example.org/report", "www.data.example.org/report"),
        ("http://example.org/cite?id =701393", "http://example.org/cite?id=701393"),
        (
            "https://host.org/tiles?x=y&view=0,0,1800,2400",
            "https://host.org/tiles?x=y&view=0,0,1800,2400",
        ),
        ("https://host.org/path;key=part?a=b", "https://host.org/path;key=part?a=b"),
        (
            "https://dx.doi.org/10.5678/001(2000)02[345:DATA]2.0.CO;2",
            "https://dx.doi.org/10.5678/001(2000)02[345:DATA]2.0.CO;2",
        ),
    ],
)
def test_structured_url_continuations_keep_source_offsets(printed, url):
    text = f"Read <{printed}>."
    (link,) = find_text_links(text, bare=False)
    assert link.url == url
    assert text[link.start : link.end] == printed


@pytest.mark.parametrize(
    ("text", "urls"),
    [
        ("Visit https:// once.", []),
        ("The label www. was used.", []),
        ("https://example.org/stats =42", ["https://example.org/stats"]),
        ("https://example.org/map,1,2,3", ["https://example.org/map"]),
        ("https://example.org/data; see also", ["https://example.org/data"]),
        (
            "https://example.org/x;https://example.net/y",
            ["https://example.org/x", "https://example.net/y"],
        ),
    ],
)
def test_prose_separators_still_end_urls(text, urls):
    assert [link.url for link in find_text_links(text)] == urls


def test_doi_url_before_an_issn_and_copyright_notice():
    doi = "https://doi.org/10.5678/example.3456"
    text = f"Read {doi}1234-5678/© 2025 Journal."
    (link,) = find_text_links(text)
    assert link.url == text[link.start : link.end] == doi
    for suffix in ("1234-5678/1", "1234-5678/", "-5678/©"):
        assert [x.url for x in find_text_links(doi + suffix)] == [doi + suffix]

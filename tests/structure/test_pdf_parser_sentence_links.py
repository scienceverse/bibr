"""PDFParser._detect_urls: a URL the sentence splitter (or a page break that
split its paragraph) cut where a line wrap broke it on a "." is joined with its
rest at the start of the next sentence."""

from bibr.export.spans import SpanLocator, url_span
from bibr.paper_contents import PaperSentence
from bibr.structure.pdf_parser import PDFParser


def _links(*sentences):
    parser = PDFParser(json_result=[])
    for sent in sentences:
        parser._detect_urls(sent)
    return [link.url for link in parser.links]


def _sent(text_id, text, paragraph_id=0, page_number=1, section_id=0):
    return PaperSentence(
        text_id=text_id,
        text=text,
        section_id=section_id,
        paragraph_id=paragraph_id,
        page_number=page_number,
    )


def test_shorter_address_printed_separately_gets_its_own_span():
    short = "https://example.org/project/"
    text = f"Version 1 ({short}1.0/) and current ({short})."
    parser = PDFParser(json_result=[])
    parser._detect_urls(_sent(1, text))
    first, second = parser.links
    locator = SpanLocator({1: text}, shared=False)
    assert url_span(locator, first, first.url) == (text.index(short), text.index(")"))
    assert url_span(locator, second, second.url) == (text.rindex(short), text.rindex(")"))


def test_the_rest_of_a_url_in_the_next_sentence_is_joined():
    assert _links(
        _sent(0, "The data are at https://doi.org/10.6084/m9.figshare."),
        _sent(1, "32196165 and https://osf.io/abc12/ hold the code."),
    ) == ["https://doi.org/10.6084/m9.figshare.32196165", "https://osf.io/abc12/"]


def test_the_rest_is_not_taken_as_a_link_of_its_own():
    assert _links(
        _sent(0, "See https://example.org/files/v2."),
        _sent(1, "0/osf.io/x for more."),
    ) == ["https://example.org/files/v2.0/osf.io/x"]


def test_a_url_that_ends_a_sentence_keeps_its_end():
    assert _links(
        _sent(0, "Code: https://github.com/org/repo."),
        _sent(1, "The results show an effect."),
    ) == ["https://github.com/org/repo"]


def test_a_page_break_that_split_the_paragraph_at_the_url_is_joined_over():
    assert _links(
        _sent(0, "At https://doi.org/10.6084/m9.figshare."),
        _sent(1, "32196165 more.", paragraph_id=1, page_number=2),
    ) == ["https://doi.org/10.6084/m9.figshare.32196165"]


def test_no_join_into_another_paragraph_on_the_same_page_or_section():
    assert _links(
        _sent(0, "At https://doi.org/10.6084/m9.figshare."),
        _sent(1, "32196165 more.", paragraph_id=1),
    ) == ["https://doi.org/10.6084/m9.figshare"]
    assert _links(
        _sent(0, "At https://doi.org/10.6084/m9.figshare."),
        _sent(1, "32196165 more.", paragraph_id=1, page_number=2, section_id=1),
    ) == ["https://doi.org/10.6084/m9.figshare"]


def test_no_join_past_a_sentence():
    assert _links(
        _sent(0, "At https://doi.org/10.6084/m9.figshare."),
        _sent(2, "32196165 more."),
    ) == ["https://doi.org/10.6084/m9.figshare"]

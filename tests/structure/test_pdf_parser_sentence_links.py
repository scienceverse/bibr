"""PDFParser._detect_urls: a URL the sentence splitter (or a page break that
split its paragraph) cut where a line wrap broke it on a "." is joined with its
rest at the start of the next sentence."""

from bibr.paper_contents import PaperSentence
from bibr.structure.pdf_parser import PDFParser


def _links(*sentences):
    parser = PDFParser(json_result=[])
    for sent in sentences:
        parser._detect_urls(sent)
    return [link.url for link in parser.links]


def _sent(text_id, text, paragraph_id=0):
    return PaperSentence(text_id=text_id, text=text, section_id=0, paragraph_id=paragraph_id)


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
        _sent(1, "32196165 more.", paragraph_id=1),
    ) == ["https://doi.org/10.6084/m9.figshare.32196165"]
    assert _links(
        _sent(0, "At https://doi.org/10.6084/m9.figshare."),
        PaperSentence(text_id=1, text="32196165 more.", section_id=1, paragraph_id=1),
    ) == ["https://doi.org/10.6084/m9.figshare"]


def test_no_join_past_a_sentence():
    assert _links(
        _sent(0, "At https://doi.org/10.6084/m9.figshare."),
        _sent(2, "32196165 more."),
    ) == ["https://doi.org/10.6084/m9.figshare"]

"""A Word file's opening as page regions (DocxParser.front_regions).

The front-matter tagger of a standard run reads them as it reads the regions of a
PDF's first pages: text, place, type size and weight, and the layout label.
"""

from __future__ import annotations

import io

import pytest

pytest.importorskip("docx")

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import parse_xml

from bibr.front_tagger.assemble import TaggedFrontMatter, assemble
from bibr.front_tagger.contract import build_tagger_input
from bibr.input.docx_front import OpeningPages, checked_front_matter
from bibr.input.docx_native import DocxParser
from bibr.schemas import TitleKeywordsLLM
from tests.front_tagger.helpers import label

_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
    'xmlns:v="urn:schemas-microsoft-com:vml"'
)
_BODY_TEXT = "Memory is what is left of an event. " * 12


def _r(text: str, *, size: float | None = None, bold: bool = False, sup: bool = False) -> str:
    props = "<w:b/>" * bold + (f'<w:sz w:val="{round(size * 2)}"/>' if size else "")
    props += '<w:vertAlign w:val="superscript"/>' * sup
    return f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>'


def _p(content: str, *, props: str = "", **run) -> str:
    runs = content if content.startswith("<") else _r(content, **run)
    return f"<w:p><w:pPr>{props}</w:pPr>{runs}</w:p>"


def _style(name: str) -> str:
    return f'<w:pStyle w:val="{name}"/>'


def _docx(body: str, change=None) -> bytes:
    doc = Document()
    for element in parse_xml(f"<w:body {_NS}>{body}</w:body>"):
        doc.element.body.insert(len(doc.element.body) - 1, element)
    if change is not None:
        change(doc)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _regions(body: str, change=None):
    parser = DocxParser(_docx(body, change))
    parser.parse()
    return parser.front_regions()


def _texts(regions) -> list[tuple[int, str]]:
    return [(region.page, region.text) for region in regions]


def _labels(regions) -> dict[str, str]:
    return {region.text: region.label for region in regions}


def test_a_title_page_becomes_rows_down_a_page():
    rows = _regions(
        _p("Memory in toddlers", props=_style("Title"))
        + _p("Ana Ruiz", props='<w:jc w:val="center"/>')
        + _p("Abstract", props=_style("Heading1"))
        + _p(_BODY_TEXT, size=10)
    )
    assert [row.label for row in rows] == ["doc_title", "text", "paragraph_title", "abstract"]
    assert [row.font_size for row in rows] == [26.0, 11.0, 14.0, 10.0]
    assert [(row.page, row.index) for row in rows] == [(0, 0), (0, 1), (0, 2), (0, 3)]
    # Down the page without overlap, a centred line in the middle, text across the page.
    assert all(a.y1 < b.y0 for a, b in zip(rows, rows[1:], strict=False))
    assert rows[0].y0 > 0 and rows[-1].y1 < 1
    assert (rows[1].x0 + rows[1].x1) / 2 == pytest.approx(0.5)
    assert rows[1].x1 - rows[1].x0 < 0.2
    assert rows[3].x1 - rows[3].x0 > 0.7
    assert rows[3].y1 - rows[3].y0 > 3 * (rows[1].y1 - rows[1].y0)


def test_a_title_without_the_title_style_is_told_by_its_type():
    title, second = "Memory in toddlers and their parents", "A longitudinal study"
    body = (
        _p("Research Article", size=10, bold=True)
        + _p(title, size=16)
        + _p(second, size=16)
        + _p("Ana Ruiz", size=12, bold=True)
        + _p("Introduction", size=16, bold=True)
        + _p(_BODY_TEXT, size=12)
    )
    labels = _labels(_regions(body))
    assert labels[title] == labels[second] == "doc_title"
    assert labels["Research Article"] == labels["Ana Ruiz"] == "paragraph_title"
    assert labels["Introduction"] == "paragraph_title"


@pytest.mark.parametrize(
    "body",
    [
        # One type for all of it: nothing says which line is the title.
        _p("Memory in toddlers", size=12, bold=True) + _p("Ana Ruiz") + _p(_BODY_TEXT, size=12),
        # The largest type is a section's name.
        _p("Memory in toddlers", size=12) + _p("Abstract", size=16) + _p(_BODY_TEXT, size=12),
        # The largest type is a paragraph of text.
        _p("Memory in toddlers", size=10) + _p(_BODY_TEXT, size=12),
    ],
)
def test_no_row_is_called_the_title_when_its_type_does_not_tell(body):
    assert "doc_title" not in _labels(_regions(body)).values()


@pytest.mark.parametrize("value", ["inf", "nan", "1e400", "-24", "0", "99999", "large", ""])
def test_a_type_size_word_cannot_set_is_ignored(value):
    title = '<w:r><w:rPr><w:sz w:val="{}"/></w:rPr><w:t>Memory in toddlers</w:t></w:r>'
    rows = _regions(_p(title.format(value)) + _p("Ana Ruiz", size=9))
    assert [(row.text, row.font_size) for row in rows] == [
        ("Memory in toddlers", 11.0),
        ("Ana Ruiz", 9.0),
    ]


def test_a_title_style_wins_over_larger_type():
    labels = _labels(
        _regions(
            _p("JOURNAL OF MEMORY", size=40)
            + _p("Memory in toddlers", props=_style("Title"))
            + _p(_BODY_TEXT)
        )
    )
    assert labels["Memory in toddlers"] == "doc_title"
    assert labels["JOURNAL OF MEMORY"] == "text"


_ONE, _TWO = "We asked 40 parents.", "Methods: a diary of six weeks."
_PAGE_BREAK = '<w:r><w:br w:type="page"/></w:r>'


@pytest.mark.parametrize(
    ("body", "abstract"),
    [
        (
            _p("Abstract", bold=True)
            + _p(_ONE)
            + _p(_TWO)
            + _p("Keywords: memory")
            + _p("Memory matters."),
            [_ONE, _TWO],
        ),
        (_p("ABSTRACT. " + _ONE) + _p("1. Introduction") + _p(_TWO), ["ABSTRACT. " + _ONE]),
        # Two languages.
        (_p("Öz") + _p(_ONE) + _p("2. Abstract:") + _p(_TWO), [_ONE, _TWO]),
        # Its heading is the last row of a page; it ends with the page it starts on.
        (
            _p(_r("Abstract") + _PAGE_BREAK) + _p(_r(_ONE) + _PAGE_BREAK) + _p("Memory matters."),
            [_ONE],
        ),
        # Nothing names it, or a sentence only opens with the word.
        (_p(_ONE) + _p(_TWO), []),
        (_p("Summary statistics of the sample are given below.") + _p(_ONE), []),
        (_p("Introduction") + _p(_ONE) + _p("4. Summary") + _p(_TWO), []),
        # The lines of a table of contents are no headings.
        (_p("Abstract 2") + _p("Methods 3") + _p("Abstract") + _p(_ONE), [_ONE]),
    ],
    ids=[
        "heading",
        "run in",
        "two languages",
        "over a page end",
        "no heading",
        "a sentence",
        "the conclusion",
        "contents",
    ],
)
def test_the_text_under_an_abstract_heading_is_labelled(body, abstract):
    rows = _regions(_p("Memory in toddlers", size=16) + _p("Ana Ruiz") + body)
    assert [row.text for row in rows if row.label == "abstract"] == abstract


@pytest.mark.parametrize(
    ("read", "abstract"),
    [
        (f"{_ONE} {_TWO} Keywords: memory, toddlers.", f"{_ONE} {_TWO}"),
        # Cut off by the tagger before its end.
        (f"{_ONE} {_TWO} Keywords: memory", f"{_ONE} {_TWO}"),
        # Nothing to cut: no keywords, or the word in a sentence of its own.
        (f"{_ONE} {_TWO}", f"{_ONE} {_TWO}"),
        (f"{_ONE} Keywords: memory was one of them.", f"{_ONE} Keywords: memory was one of them."),
    ],
)
def test_the_keywords_below_an_abstract_are_no_part_of_it(read, abstract):
    rows = _regions(_p("Abstract") + _p(_ONE) + _p(_TWO) + _p("Keywords: memory, toddlers."))
    tagged = TaggedFrontMatter(TitleKeywordsLLM(title="Memory", abstract=read), byline=None)
    checked = checked_front_matter(tagged, rows, 0.9).title_keywords
    assert (checked.title, checked.abstract) == ("Memory", abstract)


def test_an_abstract_ends_with_its_own_style():
    """A file made by Quarto prints an introduction without a heading below it."""

    def add_styles(doc):
        for name in ("Abstract", "First Paragraph"):
            doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)

    three = "Memory is what is left of an event, and parents ask about it."
    rows = _regions(
        _p("Abstract", bold=True)
        + _p(_ONE, props=_style("Abstract"))
        + _p(_TWO, props=_style("Abstract"))
        + _p(three, props=_style("FirstParagraph"))
        + _p("Method", props=_style("Heading1"))
        + _p(_BODY_TEXT),
        add_styles,
    )
    assert [row.text for row in rows if row.label == "abstract"] == [_ONE, _TWO]
    read = f"{_ONE} {_TWO} {three} Method {_BODY_TEXT.strip()}"
    tagged = TaggedFrontMatter(TitleKeywordsLLM(title="Memory", abstract=read), byline=None)
    assert checked_front_matter(tagged, rows, 0.9).title_keywords.abstract == f"{_ONE} {_TWO}"


@pytest.mark.parametrize(
    ("body", "read", "named"),
    [
        (_p("Abstract") + _p(_ONE) + _p(_TWO), f"{_ONE} {_TWO}", True),
        (_p(f"Abstract: {_ONE}") + _p(_TWO), f"{_ONE} {_TWO}", True),
        # Its parts have headings of their own.
        (_p("Abstract") + _p("Background") + _p(_ONE), f"Background {_ONE}", True),
        (_p("Dear colleague,") + _p(_ONE), _ONE, False),
        # The heading names another text.
        (_p(_TWO) + _p("Abstract") + _p(_ONE), _TWO, False),
        (
            _p("Contents") + _p("Abstract 2") + _p("Methods 3"),
            "Contents Abstract 2 Methods 3",
            False,
        ),
    ],
    ids=["heading", "run in", "structured", "no heading", "another text", "contents"],
)
def test_an_abstract_the_tagger_is_unsure_of_needs_a_heading_of_its_own(body, read, named):
    rows = _regions(_p("Memory in toddlers", size=16) + body)
    tagged = TaggedFrontMatter(
        TitleKeywordsLLM(title="Memory", abstract=read), byline=None, confidence={"abstract": 0.8}
    )
    assert checked_front_matter(tagged, rows, 0.9).title_keywords.abstract == (
        read if named else None
    )
    assert checked_front_matter(tagged, rows, 0.7).title_keywords.abstract == read


@pytest.mark.parametrize(
    ("first", "second", "byline"),
    [
        ("1", "2", "Ana Ruiz<sup>1</sup>, Ben Silva<sup>2</sup>"),
        # A raised letter is not read as the end of the name.
        ("a", "b", "Ana Ruiz <sup>a</sup>, Ben Silva <sup>b</sup>"),
    ],
)
def test_affiliation_marks_are_words_of_their_own(first, second, byline):
    rows = _regions(
        _p("Memory in toddlers", size=16)
        + _p(_r("Ana Ruiz") + _r(first, sup=True) + _r(", Ben Silva") + _r(second, sup=True))
        + _p(_r(first, sup=True) + _r("University of Bern"))
        + _p(_r(second, sup=True) + _r("University of Porto"))
    )
    assert rows[1].styled == byline
    assert rows[1].text == byline.replace("<sup>", "").replace("</sup>", "")

    inp = build_tagger_input(rows)
    tags = label(
        inp,
        ("TITLE", "Memory in toddlers"),
        ("GIVEN", "Ana"),
        ("FAMILY", "Ruiz"),
        ("AUTHOR_MARK", first),
        ("GIVEN", "Ben"),
        ("FAMILY", "Silva"),
        ("AUTHOR_MARK", second),
        ("AFF_MARK", first),
        ("AFFILIATION", "University of Bern"),
        ("AFF_MARK", second),
        ("AFFILIATION", "University of Porto"),
    )
    authors = assemble(inp, tags, [1.0] * len(tags), rules=True).byline.authors
    assert [(a.given, a.family, a.affiliation) for a in authors] == [
        ("Ana", "Ruiz", "University of Bern"),
        ("Ben", "Silva", "University of Porto"),
    ]


@pytest.mark.parametrize(
    ("before", "raised", "after", "text"),
    [
        ("Ana Ruiz", "a,b,*", ", Ben Silva", "Ana Ruiz a,b,*, Ben Silva"),
        ("the 19", "th", " century", "the 19th century"),
        ("au XIX", "e", " siècle", "au XIXe siècle"),
        ("the i", "th", " trial", "the ith trial"),
    ],
)
def test_only_the_mark_of_an_affiliation_is_set_apart(before, raised, after, text):
    assert _regions(_p(_r(before) + _r(raised, sup=True) + _r(after)))[0].text == text


def test_a_line_break_stays_in_its_row_unless_the_type_changes_with_it():
    lines = (
        _r("MEMORY IN TODDLERS", size=22)
        + "<w:r><w:br/></w:r>"
        + _r("Ana Ruiz", size=11)
        + "<w:r><w:br/></w:r>"
        + _r("University of Bern", size=11)
    )
    assert _texts(_regions(_p(lines) + _p(_BODY_TEXT[:60]))) == [
        (0, "MEMORY IN TODDLERS"),
        (0, "Ana Ruiz\nUniversity of Bern"),
        (0, _BODY_TEXT[:60].strip()),
    ]


_RENDERED = "<w:r><w:lastRenderedPageBreak/></w:r>"
_SECTION = '<w:sectPr><w:type w:val="{}"/></w:sectPr>'


@pytest.mark.parametrize(
    ("body", "pages"),
    [
        (_p("One") + _p(_PAGE_BREAK) + _p("Two"), [0, 1]),
        (_p(_r("One") + _PAGE_BREAK + _r("Two")), [0, 1]),
        (_p("One") + _p("Two", props="<w:pageBreakBefore/>"), [0, 1]),
        (_p("One") + _p("Two", props='<w:pageBreakBefore w:val="0"/>'), [0, 0]),
        # Two breaks in a row leave no empty page behind.
        (_p("One") + _p(_PAGE_BREAK) + _p("Two", props="<w:pageBreakBefore/>"), [0, 1]),
        # Where Word last broke the page: before the text of a paragraph, or inside it.
        (_p("One") + _p(_RENDERED + _r("Two")), [0, 1]),
        (_p(_r("One") + _RENDERED + _r(" and more")) + _p("Two"), [0, 1]),
        # How a section starts is said at the end of the section.
        (_p("One", props=_SECTION.format("continuous")) + _p("Two"), [0, 1]),
        (
            _p("One", props="<w:sectPr/>") + _p("Two", props=_SECTION.format("continuous")),
            [0, 0],
        ),
    ],
)
def test_the_files_page_breaks_end_its_pages(body, pages):
    assert [row.page for row in _regions(body)] == pages


def test_a_page_without_breaks_ends_where_its_rows_fill_it():
    rows = _regions("".join(_p(_BODY_TEXT) for _ in range(40)))
    assert [row.page for row in rows] == sorted(row.page for row in rows)
    assert {row.page for row in rows} == {0, 1, 2, 3, 4}  # and the reading stops there
    assert 5 < sum(row.page == 0 for row in rows) < 15
    assert all(row.y1 <= 0.92 for row in rows)


def test_a_file_that_says_where_its_pages_end_is_not_cut_by_the_estimate():
    rows = _regions(
        "".join(_p(_BODY_TEXT) for _ in range(12)) + _p(_RENDERED + _r("Page two starts here."))
    )
    assert [row.page for row in rows] == [0] * 12 + [1]
    assert all(row.y1 <= 0.92 for row in rows)  # set closer together to fit


def test_a_page_after_a_page_break_is_not_cut_by_the_estimate():
    long_page = "".join(_p(_BODY_TEXT) for _ in range(12))
    rows = _regions(_p("Memory in toddlers") + _p(_PAGE_BREAK) + long_page + _p(_PAGE_BREAK))
    assert [row.page for row in rows] == [0] + [1] * 12
    # The page after it has only the estimate again.
    rows = _regions(_p(_PAGE_BREAK) + long_page * 3)
    assert 12 < sum(row.page == 0 for row in rows) < 30
    assert 5 < sum(row.page == 1 for row in rows) < 15


def test_a_manuscript_typed_as_one_paragraph_is_read_a_page_long():
    rows = _regions(_p("Memory in toddlers", size=16) + _p(_BODY_TEXT * 200))
    assert [row.page for row in rows] == [0, 1]
    assert 5_000 < len(rows[1].text) < 20_000


_CELL = "<w:tc><w:tcPr/>{}</w:tc>"


def _table(*cells: str) -> str:
    rows = "".join(f"<w:tr>{_CELL.format(cell)}</w:tr>" for cell in cells)
    return f"<w:tbl><w:tblPr/><w:tblGrid><w:gridCol/></w:tblGrid>{rows}</w:tbl>"


def _text_box(content: str) -> str:
    """A text box as Word writes one: the shape, and a copy for older versions."""
    return (
        '<w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing><wps:txbx>'
        f"<w:txbxContent>{content}</w:txbxContent></wps:txbx></w:drawing></mc:Choice>"
        "<mc:Fallback><w:pict><v:textbox>"
        f"<w:txbxContent>{content}</w:txbxContent></v:textbox></w:pict></mc:Fallback>"
        "</mc:AlternateContent></w:r>"
    )


def _content_control(content: str) -> str:
    return f"<w:sdt><w:sdtPr/><w:sdtContent>{content}</w:sdtContent></w:sdt>"


_FRONT = _p("Memory in toddlers", size=16) + _p("Ana Ruiz") + _p("University of Bern")


@pytest.mark.parametrize(
    "front",
    [
        _FRONT,
        _table(_FRONT),
        _table(_p("Memory in toddlers", size=16), _p("Ana Ruiz"), _p("University of Bern")),
        _p(_text_box(_FRONT)),
        _table(_p(_text_box(_FRONT))),
        _content_control(_FRONT),
        _p(_content_control(_r("Memory in toddlers", size=16)))
        + _p("Ana Ruiz")
        + _p("University of Bern"),
    ],
    ids=["plain", "one cell", "cells", "text box", "box in a cell", "control", "inline control"],
)
def test_a_title_page_reads_the_same_wherever_it_is_set(front):
    rows = _regions(front + _p("Introduction", bold=True) + _p(_BODY_TEXT))
    assert [(row.label, row.text) for row in rows] == [
        ("doc_title", "Memory in toddlers"),
        ("text", "Ana Ruiz"),
        ("text", "University of Bern"),
        ("paragraph_title", "Introduction"),
        ("text", _BODY_TEXT.strip()),
    ]


def test_a_text_box_after_text_goes_below_it():
    rows = _regions(_p(_r("Memory in toddlers") + _text_box(_p("Ana Ruiz"))))
    assert _texts(rows) == [(0, "Memory in toddlers"), (0, "Ana Ruiz")]


@pytest.mark.parametrize(
    "body",
    [
        _table(*[_p("Cell")] * 1000),
        _p(_text_box(_p("Line") * 1000)),
        _p("".join(f"<w:r><w:br/></w:r>{_r('Line', size=9 + i % 2)}" for i in range(1000))),
    ],
    ids=["table", "text box", "lines of one paragraph"],
)
def test_the_reading_stops_when_the_pages_are_full(body, monkeypatch):
    added = []
    add = OpeningPages.add
    monkeypatch.setattr(OpeningPages, "add", lambda self, row: (added.append(row), add(self, row)))
    rows = _regions(body)
    assert {row.page for row in rows} == {0, 1, 2, 3, 4}
    assert len(added) <= len(rows) + 2


@pytest.mark.parametrize("label", ["Running head: ", "RUNNING TITLE: ", "Short title : "])
def test_a_running_head_typed_into_the_text_is_left_out(label):
    head, title = _r(label + "MEMORY IN TODDLERS"), "Running head impacts in toddlers"
    line_break = "<w:r><w:br/></w:r>"
    for body in (
        _p(head) + _p(title),
        _p(head + line_break + _r(title)),
        _p(_r(title) + line_break + head),
    ):
        assert _texts(_regions(body)) == [(0, title)]


@pytest.mark.parametrize(
    ("read", "title"),
    [
        ("Title: Memory in toddlers", "Memory in toddlers"),
        ("Full title : Memory: a review", "Memory: a review"),
        ("Título: La memoria", "La memoria"),
        ("Title insurance: a review", "Title insurance: a review"),
        ("Memory title: a review", "Memory title: a review"),
        ("Title:", ""),
        ("", ""),
    ],
)
def test_the_name_of_the_title_is_no_part_of_it(read, title):
    tagged = TaggedFrontMatter(TitleKeywordsLLM(title=read), byline=None)
    assert checked_front_matter(tagged, [], 0.9).title_keywords.title == title


def test_only_what_the_page_prints_is_read():
    def furnish(doc):
        doc.core_properties.author = "Properties Person"
        doc.core_properties.title = "Properties title"
        doc.sections[0].header.paragraphs[0].text = "RUNNING HEAD"
        doc.sections[0].footer.paragraphs[0].text = "Page 1"

    deleted = "<w:del><w:r><w:delText>Old Name</w:delText></w:r></w:del>"
    inserted = f"<w:ins>{_r('Ana Ruiz')}</w:ins>"
    comment = '<w:r><w:commentReference w:id="0"/></w:r>'
    hidden = "<w:r><w:rPr><w:vanish{}/></w:rPr><w:t>{}</w:t></w:r>"
    rows = _regions(
        _p("Memory in toddlers")
        + _p(deleted + inserted + comment + hidden.format("", " and Hidden Name"))
        + _p(hidden.format(' w:val="0"', "University of Bern")),
        furnish,
    )
    assert _texts(rows) == [
        (0, "Memory in toddlers"),
        (0, "Ana Ruiz"),
        (0, "University of Bern"),
    ]


def test_text_that_a_style_hides_is_not_read():
    def hide(doc):
        doc.styles.add_style("Blinded", WD_STYLE_TYPE.PARAGRAPH).font.hidden = True
        doc.styles.add_style("Below", WD_STYLE_TYPE.PARAGRAPH).base_style = doc.styles["Blinded"]
        doc.styles.add_style("Masked", WD_STYLE_TYPE.CHARACTER).font.hidden = True

    shown = '<w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>Blinded for review</w:t></w:r>'
    masked = '<w:r><w:rPr><w:rStyle w:val="Masked"/></w:rPr><w:t> Ana Ruiz</w:t></w:r>'
    rows = _regions(
        _p("Memory in toddlers")
        + _p("Ana Ruiz", props=_style("Blinded"))
        + _p("Bea Moss", props=_style("Below"))
        + _p(shown, props=_style("Blinded"))
        + _p(_r("University of Bern") + masked),
        hide,
    )
    assert _texts(rows) == [
        (0, "Memory in toddlers"),
        (0, "Blinded for review"),
        (0, "University of Bern"),
    ]


def test_a_file_without_text_has_no_rows():
    assert _regions("") == []
    assert _regions(_p("<w:r><w:br/></w:r>") + _p("   ")) == []

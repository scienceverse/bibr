"""M14: DOCX content the native parser walked straight past.

Endnotes (never loaded at all — an endnote-style bibliography, the humanities
convention, vanished entirely), ``w:sdt`` content controls (Word wraps cover
pages, abstract boxes and generated bibliographies in these), and text boxes
inside a drawing.
"""

import io
import zipfile

import pytest

from bibr.input.docx_footnotes import load_endnotes, load_footnotes
from bibr.input.docx_native import _NS, DocxParser

pytest.importorskip("docx")

_W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
_R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'

_CONTENT_TYPES = """<?xml version="1.0"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/endnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.endnotes+xml"/>
  <Override PartName="/word/footnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>
</Types>"""

_ROOT_RELS = """<?xml version="1.0"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

_DOC_RELS = """<?xml version="1.0"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId10" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/endnotes" Target="endnotes.xml"/>
  <Relationship Id="rId11" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" Target="footnotes.xml"/>
</Relationships>"""

_ENDNOTES = f"""<?xml version="1.0"?>
<w:endnotes {_W}>
  <w:endnote w:type="separator" w:id="-1"><w:p><w:r><w:t>sep</w:t></w:r></w:p></w:endnote>
  <w:endnote w:id="1"><w:p><w:r><w:t>Foucault, M. (1975). Surveiller et punir.</w:t></w:r></w:p></w:endnote>
  <w:endnote w:id="2"><w:p><w:r><w:t>Bourdieu, P. (1979). La distinction.</w:t></w:r></w:p></w:endnote>
</w:endnotes>"""

_FOOTNOTES = f"""<?xml version="1.0"?>
<w:footnotes {_W}>
  <w:footnote w:id="1"><w:p><w:r><w:t>A footnote, not an endnote.</w:t></w:r></w:p></w:footnote>
</w:footnotes>"""

_DOCUMENT = f"""<?xml version="1.0"?>
<w:document {_W} {_R}>
  <w:body>
    <w:p><w:r><w:t>Discipline emerged as a technique.</w:t>
      <w:endnoteReference w:id="1"/></w:r></w:p>
    <w:sdt>
      <w:sdtPr><w:alias w:val="Bibliography"/></w:sdtPr>
      <w:sdtContent>
        <w:p><w:r><w:t>Text inside a content control.</w:t></w:r></w:p>
      </w:sdtContent>
    </w:sdt>
    <w:p><w:r><w:t>Taste is a marker of class.</w:t>
      <w:endnoteReference w:id="2"/></w:r></w:p>
  </w:body>
</w:document>"""


def _docx_bytes(document=_DOCUMENT, *, footnotes=_FOOTNOTES):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", _CONTENT_TYPES)
        z.writestr("_rels/.rels", _ROOT_RELS)
        z.writestr("word/document.xml", document)
        z.writestr("word/_rels/document.xml.rels", _DOC_RELS)
        z.writestr("word/endnotes.xml", _ENDNOTES)
        z.writestr("word/footnotes.xml", footnotes)
    return buf.getvalue()


def _parse(document=_DOCUMENT):
    parser = DocxParser(_docx_bytes(document))
    contents = parser.parse()
    parser.apply_segmentation(
        contents, [[e.text] for e in parser.assembler.entries if e.needs_segmentation]
    )
    parser.create_content_sections(contents)
    return contents


def _export(body, segments, *, footnotes=_FOOTNOTES):
    from bibr.export.json_export import export_paper_to_json
    from bibr.input.file import InputFile, InputFormat
    from bibr.paper import Paper

    document = f'<w:document {_W} xmlns:m="{_NS["m"]}"><w:body>{body}</w:body></w:document>'
    parser = DocxParser(_docx_bytes(document, footnotes=footnotes))
    contents = parser.parse()
    parser.apply_segmentation(contents, segments)
    parser.create_content_sections(contents)
    contents.finalize_text()
    source = InputFile("paper.docx", input_format=InputFormat(".docx", "", "docx"))
    return export_paper_to_json(Paper(source, contents=contents))


def test_note_fields_use_their_own_sentence_and_share_note_rows():
    body = """
    <w:p>
      <w:r><w:t>Initial observation.</w:t><w:footnoteReference w:id="1"/>
        <w:t xml:space="preserve"> Next </w:t><w:endnoteReference w:id="1"/>
        <w:t>observation.</w:t></w:r>
      <w:ins><w:r><w:footnoteReference w:id="1"/><w:footnoteReference w:id="1"/></w:r></w:ins>
      <w:r><w:t xml:space="preserve"> Next observation.</w:t>
        <w:endnoteReference w:id="2"/></w:r>
    </w:p>"""
    paper = _export(body, [["Initial observation.", "Next observation.", "Next observation."]])

    assert [row["label"] for row in paper["footnote"]] == ["1", "1", "2"]
    assert [(row["text_id"], row["target_id"]) for row in paper["xref"]] == [
        (1, 1),
        (2, 2),
        (2, 1),
        (3, 3),
    ]
    assert all(row["start"] is row["end"] is None for row in paper["xref"])


def test_note_offsets_include_spaces_and_normalize_across_runs():
    # The first mark falls exactly at a split. The second follows one letter
    # of the next sentence, after extra spaces and a tab emitted by the walker.
    body = """
    <w:p>
      <w:r><w:t xml:space="preserve">   Cafe</w:t></w:r>
      <w:r><w:t>\u0301.</w:t><w:footnoteReference w:id="1"/>
        <w:t>Again.</w:t><w:tab/><w:t xml:space="preserve">    T</w:t>
        <w:endnoteReference w:id="2"/><w:t>hen.</w:t></w:r>
    </w:p>"""
    paper = _export(body, [["Café.", " ", "Again.", "", "Then."]])
    assert [row["text_id"] for row in paper["xref"]] == [1, 3]


@pytest.mark.parametrize("block", [False, True], ids=["in-paragraph", "body-block"])
def test_display_math_is_separate_and_neighboring_sentence_links_are_remapped(block):
    math = "<m:oMathPara><m:oMath><m:r><m:t>x=y (4)</m:t></m:r></m:oMath></m:oMathPara>"
    if block:
        math = f"</w:p>{math}<w:p>"
    body = f"""
    <w:p>
      <w:r><w:t xml:space="preserve">Given </w:t></w:r>
      <m:oMath><m:r><m:t>x</m:t></m:r></m:oMath>
      <w:r><w:t>.</w:t><w:endnoteReference w:id="1"/></w:r>
      {math}
      <w:r><w:t>See Eq. (4).</w:t><w:footnoteReference w:id="1"/>
        <w:t xml:space="preserve"> End here.</w:t></w:r>
    </w:p>"""
    paper = _export(body, [["Given $x$."], ["See Eq. (4).", "End here."]])
    (equation,) = paper["equation"]
    assert equation["latex"] == "x=y (4)"
    assert equation["label"] == "4"
    assert equation["paragraph_id"] == 2
    assert equation["text_id"] is None
    assert [(t["text_id"], t["paragraph_id"], t["text"]) for t in paper["text"][:3]] == [
        (1, 1, "Given x."),
        (2, 3, "See Eq. (4)."),
        (3, 3, "End here."),
    ]
    assert [note["text_id"] for note in paper["footnote"]] == [4, 5]
    assert sorted((x["xref_type"], x["text_id"], x["target_id"]) for x in paper["xref"]) == [
        ("equation", 2, 1),
        ("footnote", 1, 1),
        ("footnote", 2, 2),
    ]


@pytest.mark.parametrize("number", ["4", "2a", "A.1", "2.3"])
def test_tab_aligned_equation_number_resolves_without_an_extra_text_row(number):
    body = f"""
    <w:p>
      <w:r><w:tab/></w:r>
      <m:oMathPara><m:oMath><m:r><m:t>x=y</m:t></m:r></m:oMath></m:oMathPara>
      <w:r><w:tab/><w:t>(</w:t></w:r>
      <w:fldSimple w:instr="SEQ Equation"><w:r><w:t>{number}</w:t></w:r></w:fldSimple>
      <w:r><w:t>)</w:t></w:r>
    </w:p>
    <w:p><w:r><w:t>See Eq. ({number}).</w:t></w:r></w:p>"""
    paper = _export(body, [[f"See Eq. ({number})."]])
    (equation,) = paper["equation"]
    assert (equation["latex"], equation["label"]) == ("x=y", number)
    (text,) = paper["text"]
    assert (text["text_id"], text["text"]) == (1, f"See Eq. ({number}).")
    (xref,) = paper["xref"]
    assert xref["contents"] == f"Eq. ({number})"
    assert (xref["xref_type"], xref["target_id"], xref["text_id"]) == ("equation", 1, 1)


@pytest.mark.parametrize(
    ("tail", "text"),
    [
        ("<w:r><w:t>(4) in the sample.</w:t></w:r>", "(4) in the sample."),
        ("<w:r><w:br/><w:t>(4)</w:t></w:r>", "(4)"),
        ("</w:p><w:p><w:r><w:t>(4)</w:t></w:r>", "(4)"),
        ('<w:hyperlink w:anchor="other"><w:r><w:t>(4)</w:t></w:r></w:hyperlink>', "(4)"),
        ('<w:r><w:t>(4)</w:t><w:footnoteReference w:id="1"/></w:r>', "(4)"),
    ],
)
def test_display_equations_do_not_claim_prose_or_marked_text(tail, text):
    body = f"""
    <w:p>
      <m:oMathPara><m:oMath><m:r><m:t>x=y</m:t></m:r></m:oMath></m:oMathPara>
      <w:r><w:tab/></w:r>{tail}
    </w:p>"""
    paper = _export(body, [[text]])
    assert paper["equation"][0]["label"] is None
    assert paper["text"][0]["text"] == text
    if "footnoteReference" in tail:
        assert paper["xref"][0]["text_id"] == 1


def test_notes_in_empty_entries_use_prose_even_around_display_math():
    body = """
    <w:p><w:r><w:footnoteReference w:id="1"/></w:r></w:p>
    <w:p><w:r><w:t>First. Second.</w:t></w:r></w:p>
    <m:oMathPara><m:oMath><m:r><m:t>a=b</m:t></m:r></m:oMath></m:oMathPara>
    <w:p><w:r><w:t>Omitted.</w:t><w:endnoteReference w:id="1"/></w:r></w:p>"""
    paper = _export(body, [["First.", "Second."], []])
    assert [row["text_id"] for row in paper["xref"]] == [1, 2]


def test_note_without_any_body_sentence_does_not_reference_itself():
    body = '<w:p><w:r><w:t>Omitted.</w:t><w:footnoteReference w:id="1"/></w:r></w:p>'
    paper = _export(body, [[]])
    assert paper["text"][0]["kind"] == "footnote"
    assert len(paper["footnote"]) == 1
    assert paper["xref"] == []


class TestEndnoteLoading:
    def test_endnotes_are_read_from_their_own_part(self):
        import docx

        doc = docx.Document(io.BytesIO(_docx_bytes()))
        notes = load_endnotes(doc)

        assert notes == {
            "1": "Foucault, M. (1975). Surveiller et punir.",
            "2": "Bourdieu, P. (1979). La distinction.",
        }

    def test_separators_are_skipped(self):
        import docx

        doc = docx.Document(io.BytesIO(_docx_bytes()))
        assert "-1" not in load_endnotes(doc)

    def test_footnotes_still_load_from_their_own_id_space(self):
        import docx

        doc = docx.Document(io.BytesIO(_docx_bytes()))
        # Both parts have an id "1"; they must not be merged.
        assert load_footnotes(doc)["1"] == "A footnote, not an endnote."
        assert load_endnotes(doc)["1"].startswith("Foucault")


class TestEndnotesReachTheDocument:
    def test_endnote_text_becomes_sentences(self):
        contents = _parse()
        text = " ".join(s.text for s in contents.sentences)

        assert "Surveiller et punir" in text
        assert "La distinction" in text

    def test_endnote_sections_are_labelled_as_endnotes(self):
        contents = _parse()
        headers = [s.header for s in contents.sections]

        assert "Endnote 1" in headers
        assert "Endnote 2" in headers

    def test_endnotes_are_numbered_within_their_own_kind(self):
        contents = _parse()
        foot_xrefs = [x for x in contents.xrefs if x.xref_type == "foot"]

        assert [x.contents for x in foot_xrefs] == ["1", "2"]


class TestContentControls:
    def test_paragraphs_inside_an_sdt_are_parsed(self):
        contents = _parse()
        text = " ".join(s.text for s in contents.sentences)

        assert "Text inside a content control." in text


class TestTextBoxes:
    def test_text_inside_a_drawing_text_box_is_kept(self):
        document = f"""<?xml version="1.0"?>
<w:document {_W} {_R}>
  <w:body>
    <w:p><w:r>
      <w:t>Body sentence.</w:t>
      <w:drawing>
        <w:txbxContent>
          <w:p><w:r><w:t>Boxed pull quote.</w:t></w:r></w:p>
        </w:txbxContent>
      </w:drawing>
    </w:r></w:p>
  </w:body>
</w:document>"""
        contents = _parse(document)
        text = " ".join(s.text for s in contents.sentences)

        assert "Boxed pull quote." in text


def test_notes_referenced_only_in_heading_caption_and_table_cell_are_preserved():
    from bibr.export.json_export import export_paper_to_json
    from bibr.input.file import InputFile, InputFormat
    from bibr.paper import Paper

    footnotes_xml = f"""<?xml version="1.0"?>
<w:footnotes {_W}>
  <w:footnote w:id="1"><w:p><w:r><w:t>Heading funding footnote.</w:t></w:r></w:p></w:footnote>
  <w:footnote w:id="2"><w:p><w:r><w:t>Table caption footnote.</w:t></w:r></w:p></w:footnote>
  <w:footnote w:id="3"><w:p><w:r><w:t>Table cell footnote.</w:t></w:r></w:p></w:footnote>
</w:footnotes>"""
    styles_xml = f"""<?xml version="1.0"?>
<w:styles {_W}>
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style>
  <w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/></w:style>
</w:styles>"""
    content_types = """<?xml version="1.0"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/endnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.endnotes+xml"/>
  <Override PartName="/word/footnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>
</Types>"""
    doc_rels = """<?xml version="1.0"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId9" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rId10" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/endnotes" Target="endnotes.xml"/>
  <Relationship Id="rId11" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" Target="footnotes.xml"/>
</Relationships>"""
    body = """
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>Results</w:t><w:footnoteReference w:id="1"/></w:r>
    </w:p>
    <w:p><w:r><w:t>Main body sentence.</w:t></w:r></w:p>
    <w:p>
      <w:pPr><w:pStyle w:val="Caption"/></w:pPr>
      <w:r><w:t>Table 1. Summary</w:t><w:footnoteReference w:id="2"/></w:r>
    </w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Group</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Value</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Control</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>42</w:t><w:footnoteReference w:id="3"/></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>"""
    document = f'<w:document {_W} xmlns:m="{_NS["m"]}"><w:body>{body}</w:body></w:document>'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", _ROOT_RELS)
        z.writestr("word/document.xml", document)
        z.writestr("word/_rels/document.xml.rels", doc_rels)
        z.writestr("word/styles.xml", styles_xml)
        z.writestr("word/endnotes.xml", _ENDNOTES)
        z.writestr("word/footnotes.xml", footnotes_xml)

    parser = DocxParser(buf.getvalue())
    contents = parser.parse()
    parser.apply_segmentation(contents, [["Main body sentence."]])
    parser.create_content_sections(contents)
    contents.finalize_text()
    paper = export_paper_to_json(
        Paper(
            InputFile("paper.docx", input_format=InputFormat(".docx", "", "docx")),
            contents=contents,
        )
    )
    note_texts = [row["text"] for row in paper["text"] if row["kind"] == "footnote"]
    assert note_texts == [
        "Heading funding footnote.",
        "Table caption footnote.",
        "Table cell footnote.",
    ]
    assert len(paper["footnote"]) == 3
    caption_rows = [row for row in paper["text"] if row["kind"] == "caption"]
    assert len(caption_rows) == 1
    foot_xrefs = [x for x in paper["xref"] if x["xref_type"] == "footnote"]
    assert [(x["text_id"], x["target_id"]) for x in foot_xrefs] == [(caption_rows[0]["text_id"], 2)]

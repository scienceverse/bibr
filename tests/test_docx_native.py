"""Tests for bibr.input.docx_native.DocxParser."""

import io

import pytest

pytest.importorskip("docx")

from docx import Document

from bibr.input.docx_native import _NS, DocxParser
from bibr.paper_contents import CanonicalSection

_NS_W = _NS["w"]


def _make_docx_bytes(build_fn) -> bytes:
    """Helper: build a python-docx Document via callback, return DOCX bytes."""
    doc = Document()
    build_fn(doc)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestDocxParserHeadings:
    def test_title_and_headings_become_sections(self):
        def build(doc):
            doc.add_heading("My Paper Title", level=0)  # Title style
            doc.add_heading("Introduction", level=1)
            doc.add_paragraph("Intro body text.")
            doc.add_heading("Methods", level=1)
            doc.add_paragraph("Method body text.")

        contents = _parse(build)
        headers = [s.header for s in contents.sections if s.level > 0]
        assert "My Paper Title" in headers
        assert "Introduction" in headers
        assert "Methods" in headers

    def test_heading_levels_preserved(self):
        def build(doc):
            doc.add_heading("Methods", level=1)
            doc.add_heading("Participants", level=2)
            doc.add_heading("Eligibility", level=3)

        contents = _parse(build)
        levels = {s.header: s.level for s in contents.sections if s.level > 0}
        assert levels["Methods"] == 1
        assert levels["Participants"] == 2
        assert levels["Eligibility"] == 3

    def test_detected_title_from_heading_one_when_no_title_style(self):
        def build(doc):
            # No Title style — first Heading 1 should be picked up
            doc.add_heading("Paper About X", level=1)
            doc.add_paragraph("Body text.")

        contents = _parse(build)
        assert contents.detected_title == "Paper About X"

    def test_numbering_deepens_level(self):
        def build(doc):
            # All paragraph_title-equivalent (Heading 2 in DOCX); numbering pushes deeper
            doc.add_heading("Methods", level=2)
            doc.add_heading("2.3.1 Sub-procedure", level=2)

        contents = _parse(build)
        sub = next(s for s in contents.sections if s.header.startswith("2.3.1"))
        assert sub.level == 3


class TestDocxParserBody:
    def test_body_paragraphs_become_sentences(self):
        def build(doc):
            doc.add_heading("Introduction", level=1)
            doc.add_paragraph("This is the first sentence. This is the second sentence.")

        parser = DocxParser(_make_docx_bytes(build))
        contents = parser.parse()
        # Pre-segmentation: deferred entries exist, sentences empty
        assert len(parser._deferred_texts) == 1
        assert contents.sentences == []
        # Apply trivial single-segment fallback
        parser.apply_segmentation(
            contents,
            [["This is the first sentence.", "This is the second sentence."]],
        )
        assert len(contents.sentences) == 2
        assert contents.sentences[0].text.startswith("This is the first")

    def test_section_assignment(self):
        def build(doc):
            doc.add_heading("Methods", level=1)
            doc.add_paragraph("Methods body.")

        parser = DocxParser(_make_docx_bytes(build))
        contents = parser.parse()
        parser.apply_segmentation(contents, [["Methods body."]])
        methods_sec = next(s for s in contents.sections if s.header == "Methods")
        assert contents.sentences[0].section_id == methods_sec.section_id


class TestDocxParserTables:
    def test_table_extracted(self):
        def build(doc):
            doc.add_heading("Results", level=1)
            t = doc.add_table(rows=2, cols=2)
            t.cell(0, 0).text = "A"
            t.cell(0, 1).text = "B"
            t.cell(1, 0).text = "1"
            t.cell(1, 1).text = "2"

        contents = _parse(build)
        assert len(contents.tables) == 1
        tbl = contents.tables[0]
        assert tbl.df.columns.tolist() == ["A", "B"]
        assert tbl.df.iloc[0].tolist() == ["1", "2"]


def _add_table(doc, first_cell: str = "A"):
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = first_cell
    table.cell(0, 1).text = "B"
    table.cell(1, 0).text = "1"
    table.cell(1, 1).text = "2"


def _body_texts(parser: DocxParser) -> list[str]:
    return [text for text, *_ in parser._deferred_texts]


class TestDocxParserTableCaptions:
    """A Caption-styled paragraph next to a table is its caption, as a
    picture's is; it used to stay in the body and leave the table uncaptioned."""

    def test_caption_above_a_table_is_its_caption_and_leaves_the_body(self):
        def build(doc):
            doc.add_heading("Results", level=1)
            doc.add_paragraph("Table 2. Demographics", style="Caption")
            doc.add_paragraph("")
            _add_table(doc)
            doc.add_paragraph("Table 2 shows the sample.")

        parser = DocxParser(_make_docx_bytes(build))
        contents = parser.parse()
        (table,) = contents.tables
        assert (table.caption, table.label) == ("Table 2. Demographics", "2")
        assert _body_texts(parser) == ["Table 2 shows the sample."]

        parser.apply_segmentation(contents, [["Table 2 shows the sample."]])
        assert [(x.xref_type, x.xref_id, x.tier) for x in contents.xrefs] == [
            ("table", table.table_id, "label")
        ]

    def test_back_to_back_tables_with_captions_below(self):
        def build(doc):
            _add_table(doc, "First")
            doc.add_paragraph("Table 1. First", style="Caption")
            _add_table(doc, "Second")
            doc.add_paragraph("Table 2. Second", style="Caption")

        parser = DocxParser(_make_docx_bytes(build))
        contents = parser.parse()
        assert [(t.df.columns[0], t.caption) for t in contents.tables] == [
            ("First", "Table 1. First"),
            ("Second", "Table 2. Second"),
        ]
        assert _body_texts(parser) == []

    def test_back_to_back_tables_with_captions_above(self):
        def build(doc):
            doc.add_paragraph("Table 1. First", style="Caption")
            _add_table(doc, "First")
            doc.add_paragraph("Table 2. Second", style="Caption")
            _add_table(doc, "Second")

        contents = DocxParser(_make_docx_bytes(build)).parse()
        assert [(t.df.columns[0], t.label) for t in contents.tables] == [
            ("First", "1"),
            ("Second", "2"),
        ]

    def test_a_style_based_on_caption_counts(self):
        from docx.enum.style import WD_STYLE_TYPE

        def build(doc):
            style = doc.styles.add_style("Table Caption", WD_STYLE_TYPE.PARAGRAPH)
            style.base_style = doc.styles["Caption"]
            doc.add_paragraph("Table S1: Robustness", style="Table Caption")
            _add_table(doc)

        (table,) = DocxParser(_make_docx_bytes(build)).parse().tables
        assert (table.caption, table.label) == ("Table S1: Robustness", "S1")

    def test_a_dropped_table_caption_is_not_given_to_an_uncaptioned_picture(self):
        def build(doc):
            doc.add_picture(io.BytesIO(_png_bytes()))
            doc.add_paragraph("Table 1. Counts", style="Caption")
            doc.add_table(rows=0, cols=1)

        parser = DocxParser(_make_docx_bytes(build))
        contents = parser.parse()
        assert contents.tables == []
        assert contents.figures[0].caption is None
        assert _body_texts(parser) == ["Table 1. Counts"]

    def test_figure_captions_stay_with_the_figures(self):
        def build(doc):
            doc.add_picture(io.BytesIO(_png_bytes()))
            _add_table(doc)
            # Under a table, but it names a figure.
            doc.add_paragraph("Figure 1. A plot", style="Caption")
            doc.add_picture(io.BytesIO(_png_bytes()))
            # Above a table, but directly under a picture.
            doc.add_paragraph("Participant flow", style="Caption")
            _add_table(doc)

        contents = DocxParser(_make_docx_bytes(build)).parse()
        assert [t.caption for t in contents.tables] == [None, None]
        assert [(f.caption, f.label) for f in contents.figures] == [
            ("Figure 1. A plot", "1"),
            ("Participant flow", None),
        ]


class TestDocxParserUrls:
    def test_url_in_body_detected(self):
        def build(doc):
            doc.add_heading("Methods", level=1)
            doc.add_paragraph("See https://example.com/data for more.")

        parser = DocxParser(_make_docx_bytes(build))
        contents = parser.parse()
        parser.apply_segmentation(contents, [["See https://example.com/data for more."]])
        urls = [link.url for link in contents.links]
        assert "https://example.com/data" in urls


class TestDocxParserContentSections:
    def test_create_content_sections_adds_table_section(self):
        def build(doc):
            doc.add_heading("Results", level=1)
            t = doc.add_table(rows=1, cols=1)
            t.cell(0, 0).text = "X"

        parser = DocxParser(_make_docx_bytes(build))
        contents = parser.parse()
        parser.apply_segmentation(contents, [])  # no body paragraphs
        parser.create_content_sections(contents)
        table_sections = [s for s in contents.sections if s.section_type == CanonicalSection.TABLE]
        assert len(table_sections) == 1
        assert table_sections[0].header == "Table 1"


def _parse(build_fn):
    """Convenience: build DOCX, parse, apply trivial segmentation per deferred entry."""
    parser = DocxParser(_make_docx_bytes(build_fn))
    contents = parser.parse()
    n_seg = sum(1 for _, _, _, needs_seg, _ in parser._deferred_texts if needs_seg)
    parser.apply_segmentation(contents, [[] for _ in range(n_seg)])
    return contents


# ----- Footnote helper -----


class TestLoadFootnotes:
    def test_returns_empty_when_no_footnotes_part(self):
        from bibr.input.docx_native import _load_footnotes

        doc_bytes = _make_docx_bytes(lambda d: d.add_paragraph("Plain body."))
        doc = Document(io.BytesIO(doc_bytes))
        # python-docx may or may not expose footnotes_part on a no-footnotes doc
        assert _load_footnotes(doc) == {}

    def test_parses_footnote_text_and_skips_separators(self):
        """Synthesize a footnotes_part on a stub doc."""
        from lxml import etree

        from bibr.input.docx_native import _NS, _load_footnotes

        w = _NS["w"]
        xml = f"""
        <w:footnotes xmlns:w="{w}">
          <w:footnote w:type="separator" w:id="-1"/>
          <w:footnote w:type="continuationSeparator" w:id="0"/>
          <w:footnote w:id="1">
            <w:p><w:r><w:t>First footnote text.</w:t></w:r></w:p>
          </w:footnote>
          <w:footnote w:id="2">
            <w:p><w:r><w:t>Second </w:t></w:r><w:r><w:t>footnote.</w:t></w:r></w:p>
          </w:footnote>
        </w:footnotes>
        """
        root = etree.fromstring(xml.strip())

        class _FakePart:
            element = root

        class _FakeDoc:
            class part:
                footnotes_part = _FakePart()

        out = _load_footnotes(_FakeDoc())
        assert out == {"1": "First footnote text.", "2": "Second footnote."}


# ----- OMML helper -----


class TestOmmlToText:
    def test_extracts_concatenated_math_text(self):
        from lxml import etree

        from bibr.input.docx_native import _NS, _omml_to_text

        m = _NS["m"]
        xml = f"""
        <m:oMath xmlns:m="{m}">
          <m:r><m:t>x</m:t></m:r>
          <m:r><m:t>+</m:t></m:r>
          <m:r><m:t>y</m:t></m:r>
        </m:oMath>
        """
        el = etree.fromstring(xml.strip())
        assert _omml_to_text(el) == "x+y"


# ----- Inline images -----


def _png_bytes() -> bytes:
    """Tiny 1x1 PNG (red pixel)."""
    import base64

    # 1x1 red PNG
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )


class TestDocxParserImages:
    def test_deleted_drawing_is_not_a_barrier_to_a_caption(self):
        from docx.oxml import OxmlElement

        def build(doc):
            doc.add_picture(io.BytesIO(_png_bytes()))
            doc.add_picture(io.BytesIO(_png_bytes()))
            p = doc.paragraphs[-1]._p
            deleted = OxmlElement("w:del")
            deleted.append(p.r_lst[0])
            p.append(deleted)
            doc.add_paragraph("Figure 1. Updated", style="Caption")

        parser = DocxParser(_make_docx_bytes(build))
        (figure,) = parser.parse().figures
        assert figure.caption == "Figure 1. Updated"
        assert not _body_texts(parser)

    def test_heading_image_cannot_claim_a_following_figure_caption(self):
        def build(doc):
            doc.add_heading("Results", level=1).add_run().add_picture(io.BytesIO(_png_bytes()))
            for n in (1, 2):
                doc.add_paragraph(f"Figure {n}. Curve", style="Caption")
                doc.add_picture(io.BytesIO(_png_bytes()))

        figures = DocxParser(_make_docx_bytes(build)).parse().figures
        assert [f.caption for f in figures] == ["Figure 1. Curve", "Figure 2. Curve"]

    def test_extra_panel_captions_stay_with_their_own_picture_paragraph(self):
        def add_pair(doc):
            p = doc.add_paragraph()
            for _ in range(2):
                p.add_run().add_picture(io.BytesIO(_png_bytes()))

        def build(doc):
            add_pair(doc)
            doc.add_paragraph("Figure 1. Both panels", style="Caption")
            doc.add_paragraph("Body prose.")
            add_pair(doc)
            doc.add_paragraph("Figure 2a. Left", style="Caption")
            doc.add_paragraph("Figure 2b. Right", style="Caption")

        figures = DocxParser(_make_docx_bytes(build)).parse().figures
        assert [f.caption for f in figures] == [
            "Figure 1. Both panels",
            None,
            "Figure 2a. Left",
            "Figure 2b. Right",
        ]

    def test_explicit_figure_caption_can_follow_prose(self):
        def build(doc):
            doc.add_picture(io.BytesIO(_png_bytes()))
            doc.add_paragraph("Source data are from 2025.")
            doc.add_paragraph("Figure 1. Plot", style="Caption")

        parser = DocxParser(_make_docx_bytes(build))
        (figure,) = parser.parse().figures
        assert figure.caption == "Figure 1. Plot"
        assert _body_texts(parser) == ["Source data are from 2025."]

    def test_distant_unnumbered_table_caption_stays_in_body_if_table_dropped(self):
        def build(doc):
            doc.add_picture(io.BytesIO(_png_bytes()))
            doc.add_paragraph("Some text.")
            doc.add_paragraph("Demographics", style="Caption")
            doc.add_table(rows=0, cols=1)

        parser = DocxParser(_make_docx_bytes(build))
        (figure,) = parser.parse().figures
        assert figure.caption is None
        assert _body_texts(parser) == ["Some text.", "Demographics"]

    def test_external_image_still_votes_for_captions_above(self):
        def build(doc):
            doc.add_paragraph("Figure 1. First", style="Caption")
            doc.add_picture(io.BytesIO(_png_bytes()))
            doc.add_paragraph("Figure 2. External", style="Caption")
            doc.add_picture(io.BytesIO(_png_bytes()))
            blip = next(doc.paragraphs[-1]._p.iter(f"{{{_NS['a']}}}blip"))
            del blip.attrib[f"{{{_NS['r']}}}embed"]
            blip.set(f"{{{_NS['r']}}}link", "rIdExternal")

        parser = DocxParser(_make_docx_bytes(build))
        (figure,) = parser.parse().figures
        assert figure.caption == "Figure 1. First"
        assert _body_texts(parser) == ["Figure 2. External"]

    def test_caption_style_with_a_picture_cannot_drain_an_earlier_figure(self):
        def build(doc):
            doc.add_picture(io.BytesIO(_png_bytes()))
            doc.add_paragraph("Some text.")
            p = doc.add_paragraph("Source.", style="Caption")
            p.add_run().add_picture(io.BytesIO(_png_bytes()))
            doc.add_paragraph("Figure 2. Chart", style="Caption")

        parser = DocxParser(_make_docx_bytes(build))
        assert [f.caption for f in parser.parse().figures] == [None, "Figure 2. Chart"]
        assert _body_texts(parser) == ["Some text.", "Source."]

    @pytest.mark.parametrize("reason", ["heading", "deleted"])
    def test_skipped_picture_does_not_spend_figure_budget(self, reason, monkeypatch):
        monkeypatch.setattr("bibr.input.docx_native._MAX_FIGURES", 1)

        def build(doc):
            if reason == "heading":
                doc.add_heading("Heading", level=1).add_run().add_picture(io.BytesIO(_png_bytes()))
            else:
                from docx.oxml import OxmlElement

                doc.add_picture(io.BytesIO(_png_bytes()))
                p = doc.paragraphs[-1]._p
                deleted = OxmlElement("w:del")
                deleted.append(p.r_lst[0])
                p.append(deleted)
            doc.add_paragraph("Figure 1. Skipped", style="Caption")
            doc.add_paragraph("Some text.")
            doc.add_picture(io.BytesIO(_png_bytes()))
            doc.add_paragraph("Figure 2. Chart", style="Caption")

        parser = DocxParser(_make_docx_bytes(build))
        (figure,) = parser.parse().figures
        assert figure.caption == "Figure 2. Chart"
        assert _body_texts(parser) == ["Figure 1. Skipped", "Some text."]

    @pytest.mark.parametrize("caption_first", [False, True])
    @pytest.mark.parametrize("reason", ["missing", "over_limit"])
    def test_unavailable_picture_keeps_its_caption_in_the_body(
        self, caption_first, reason, monkeypatch
    ):
        if reason == "over_limit":
            monkeypatch.setattr("bibr.input.docx_native._MAX_FIGURES", 1)

        def build(doc):
            doc.add_picture(io.BytesIO(_png_bytes()))
            doc.add_paragraph("Some text.")
            if caption_first:
                doc.add_paragraph("Figure 2. Trend", style="Caption")
            doc.add_picture(io.BytesIO(_png_bytes()))
            if reason == "missing":
                blip = next(doc.paragraphs[-1]._p.iter(f"{{{_NS['a']}}}blip"))
                blip.set(f"{{{_NS['r']}}}embed", "rIdMissing")
            if not caption_first:
                doc.add_paragraph("Figure 2. Trend", style="Caption")

        parser = DocxParser(_make_docx_bytes(build))
        (figure,) = parser.parse().figures
        assert figure.caption is None
        assert _body_texts(parser) == ["Some text.", "Figure 2. Trend"]

    def test_inline_image_creates_figure(self):
        def build(doc):
            doc.add_heading("Results", level=1)
            doc.add_picture(io.BytesIO(_png_bytes()))
            doc.add_paragraph("Figure 1: A red dot.", style="Caption")

        parser = DocxParser(_make_docx_bytes(build))
        contents = parser.parse()
        # No body sentences after caption is consumed, so no segments needed
        n_seg = sum(1 for _, _, _, ns, _ in parser._deferred_texts if ns)
        parser.apply_segmentation(contents, [[] for _ in range(n_seg)])
        parser.create_content_sections(contents)

        assert len(contents.figures) == 1
        fig = contents.figures[0]
        assert fig.caption == "Figure 1: A red dot."
        assert fig.label == "1"
        assert fig.image_b64 is not None and len(fig.image_b64) > 0

        from bibr.paper_contents import CanonicalSection

        fig_sections = [s for s in contents.sections if s.section_type == CanonicalSection.FIGURE]
        assert len(fig_sections) == 1
        assert fig_sections[0].header == "Figure 1"

    def test_a_caption_refers_to_another_figure(self):
        def build(doc):
            for caption in ("Figure 1: A red dot.", "Figure 2: Colours as in Figure 1."):
                doc.add_picture(io.BytesIO(_png_bytes()))
                doc.add_paragraph(caption, style="Caption")

        parser = DocxParser(_make_docx_bytes(build))
        contents = parser.parse()
        parser.apply_segmentation(contents, [])
        parser.create_content_sections(contents)
        assert [(x.xref_type, x.xref_id, x.contents) for x in contents.xrefs] == [
            ("figure", contents.figures[0].figure_id, "Figure 1")
        ]


# ----- Display math -----


class TestDocxParserDisplayMath:
    def test_omath_para_emitted_as_formula_deferred(self):
        from docx.oxml.ns import qn
        from lxml import etree

        from bibr.input.docx_native import _NS

        m = _NS["m"]
        # Build a doc, then inject an oMathPara block after a heading
        doc = Document()
        doc.add_heading("Methods", level=1)
        body = doc.element.body
        # Construct <m:oMathPara><m:oMath><m:r><m:t>E=mc^2</m:t></m:r></m:oMath></m:oMathPara>
        omath_para_xml = f"""
        <m:oMathPara xmlns:m="{m}">
          <m:oMath><m:r><m:t>E=mc^2</m:t></m:r></m:oMath>
        </m:oMathPara>
        """
        omath_para = etree.fromstring(omath_para_xml.strip())
        # Insert before sectPr (last child)
        sectpr = body.find(qn("w:sectPr"))
        if sectpr is not None:
            sectpr.addprevious(omath_para)
        else:
            body.append(omath_para)

        buf = io.BytesIO()
        doc.save(buf)
        parser = DocxParser(buf.getvalue())
        parser.parse()
        formula_entries = [t for t in parser._deferred_texts if t[4]]  # is_formula
        assert any("E=mc^2" in entry[0] for entry in formula_entries)
        assert all(entry[0].startswith("$$") for entry in formula_entries)


# ----- Footnotes integration -----


class TestDocxParserFootnotes:
    def test_footnote_creates_section_and_xref(self):
        """Inject a footnoteReference + footnotes_part directly via XML."""
        from docx.opc.constants import CONTENT_TYPE as CT
        from docx.opc.constants import RELATIONSHIP_TYPE as RT
        from docx.opc.packuri import PackURI
        from docx.oxml.ns import qn
        from docx.parts.story import StoryPart
        from lxml import etree

        from bibr.input.docx_native import _NS

        w = _NS["w"]

        doc = Document()
        doc.add_heading("Intro", level=1)
        para = doc.add_paragraph("Body text with footnote.")
        # Insert a footnoteReference inside a new run at the end of para
        run = para.add_run()
        ref = etree.SubElement(run._r, qn("w:footnoteReference"))
        ref.set(qn("w:id"), "1")

        # Add a footnotes part with one real footnote (id=1)
        footnotes_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:footnotes xmlns:w="{w}">
          <w:footnote w:id="1">
            <w:p><w:r><w:t>This is a footnote.</w:t></w:r></w:p>
          </w:footnote>
        </w:footnotes>"""
        partname = PackURI("/word/footnotes.xml")
        fn_part = StoryPart(
            partname,
            CT.WML_FOOTNOTES,
            etree.fromstring(footnotes_xml.strip().encode("utf-8")),
            doc.part.package,
        )
        doc.part.relate_to(fn_part, RT.FOOTNOTES)

        buf = io.BytesIO()
        doc.save(buf)

        parser = DocxParser(buf.getvalue())
        contents = parser.parse()
        n_seg = sum(1 for _, _, _, ns, _ in parser._deferred_texts if ns)
        parser.apply_segmentation(contents, [["Body text with footnote."] for _ in range(n_seg)])
        parser.create_content_sections(contents)

        from bibr.paper_contents import CanonicalSection

        fn_sections = [s for s in contents.sections if s.section_type == CanonicalSection.FOOTNOTE]
        assert len(fn_sections) == 1
        # Footnote content present as a sentence
        fn_sentences = [s for s in contents.sentences if s.section_id == fn_sections[0].section_id]
        assert any("This is a footnote." in s.text for s in fn_sentences)
        # Xref linking the body sentence to the footnote; xref_id is the
        # footnote's own text row (matches PDFParser, see PaperXref docs).
        xrefs = [x for x in contents.xrefs if x.xref_type == "foot"]
        assert len(xrefs) == 1
        assert xrefs[0].xref_id == fn_sentences[0].text_id


# ----- Run-level separators (w:br / w:tab / w:cr) -----


def _deferred_texts(build_fn) -> list[str]:
    """Paragraph text as the parser buffered it, before segmentation."""
    parser = DocxParser(_make_docx_bytes(build_fn))
    parser.parse()
    return [entry[0] for entry in parser._deferred_texts]


class TestRunSeparators:
    """python-docx writes plain strings, so no fixture ever emitted these."""

    def test_line_break_separates_words(self):
        def build(doc):
            para = doc.add_paragraph()
            run = para.add_run("Cognitive load and recall")
            run.add_break()
            run.add_text("Jane Smith")

        assert _deferred_texts(build) == ["Cognitive load and recall Jane Smith"]

    def test_tab_separates_words(self):
        def build(doc):
            para = doc.add_paragraph()
            run = para.add_run("Table 1")
            run.add_tab()
            run.add_text("Descriptive statistics")

        assert _deferred_texts(build) == ["Table 1 Descriptive statistics"]

    def test_a_shift_enter_title_block_stays_readable(self):
        def build(doc):
            para = doc.add_paragraph()
            run = para.add_run("Cognitive load and recall")
            for line in ("Jane Smith", "Department of Psychology", "jane.smith@example.edu"):
                run.add_break()
                run.add_text(line)

        assert _deferred_texts(build) == [
            "Cognitive load and recall Jane Smith Department of Psychology jane.smith@example.edu"
        ]

    def test_adjacent_runs_still_concatenate_untouched(self):
        """Word splits runs mid-word for formatting — no separator may appear."""

        def build(doc):
            para = doc.add_paragraph()
            para.add_run("Hyper")
            para.add_run("tension").bold = True

        assert _deferred_texts(build) == ["Hypertension"]

    def test_a_break_next_to_existing_whitespace_is_not_doubled(self):
        def build(doc):
            para = doc.add_paragraph()
            run = para.add_run("Methods ")
            run.add_break()
            run.add_text("We did things.")

        assert _deferred_texts(build) == ["Methods We did things."]


class TestNoteSeparators:
    def test_breaks_and_paragraphs_separate_endnote_text(self):
        from lxml import etree

        from bibr.input.docx_footnotes import load_endnotes

        w = _NS_W
        xml = f"""
        <w:endnotes xmlns:w="{w}">
          <w:endnote w:id="1">
            <w:p><w:r><w:t>Smith, J.</w:t><w:tab/><w:t>2020</w:t>
              <w:br/><w:t>Title of the work</w:t></w:r></w:p>
            <w:p><w:r><w:t>Journal of Testing.</w:t></w:r></w:p>
          </w:endnote>
        </w:endnotes>
        """

        class _FakePart:
            element = etree.fromstring(xml.strip())

        class _FakeDoc:
            class part:
                endnotes_part = _FakePart()

        assert load_endnotes(_FakeDoc()) == {
            "1": "Smith, J. 2020 Title of the work Journal of Testing."
        }


def test_docx_sentences_are_not_ocr_text_and_keep_their_prose():
    """Late cleanup assumed OCR input and fused "a 2 x 2 design" into "a2x2"
    and dropped the underscores from ``age_group``."""
    prose = "Participants completed a 2 x 2 x 3 design; age_group was coded 1 2 3."

    def build(doc):
        doc.add_heading("Method", level=1)
        doc.add_paragraph(prose)

    parser = DocxParser(_make_docx_bytes(build))
    contents = parser.parse()
    parser.apply_segmentation(
        contents, [[entry.text] for entry in parser.assembler.entries if entry.needs_segmentation]
    )
    parser.create_content_sections(contents)

    contents.finalize_text()
    assert prose in [s.text for s in contents.sentences]
    assert all(sentence.from_ocr is False for sentence in contents.sentences)


def test_docx_captions_and_footnotes_are_not_ocr_text():
    """Captions and footnotes are document text too: the late cleanup's
    spaced-run collapse turned "items 1 2 3" into "items 123"."""
    from docx.opc.constants import CONTENT_TYPE as CT
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.opc.packuri import PackURI
    from docx.oxml.ns import qn
    from docx.parts.story import StoryPart
    from lxml import etree

    figure_caption = "Figure 1. Scores on items 1 2 3 by age_group."
    table_caption = "Table 1. Items 1 2 3 by age_group."
    note = "Contact john_smith@uni.edu about items 1 2 3."

    doc = Document()
    doc.add_heading("Results", level=1)
    paragraph = doc.add_paragraph("Body text with a note.")
    reference = etree.SubElement(paragraph.add_run()._r, qn("w:footnoteReference"))
    reference.set(qn("w:id"), "1")
    doc.add_picture(io.BytesIO(_png_bytes()))
    doc.add_paragraph(figure_caption, style="Caption")
    doc.add_paragraph("")
    doc.add_paragraph(table_caption, style="Caption")
    _add_table(doc)
    footnotes = (
        f'<w:footnotes xmlns:w="{_NS_W}"><w:footnote w:id="1">'
        f"<w:p><w:r><w:t>{note}</w:t></w:r></w:p></w:footnote></w:footnotes>"
    )
    doc.part.relate_to(
        StoryPart(
            PackURI("/word/footnotes.xml"),
            CT.WML_FOOTNOTES,
            etree.fromstring(footnotes.encode()),
            doc.part.package,
        ),
        RT.FOOTNOTES,
    )
    buf = io.BytesIO()
    doc.save(buf)

    parser = DocxParser(buf.getvalue())
    contents = parser.parse()
    parser.apply_segmentation(
        contents, [[entry.text] for entry in parser.assembler.entries if entry.needs_segmentation]
    )
    parser.create_content_sections(contents)
    contents.finalize_text()

    texts = [s.text for s in contents.sentences]
    for expected in (figure_caption, table_caption, note):
        assert any(expected in text for text in texts), (expected, texts)
    assert all(sentence.from_ocr is False for sentence in contents.sentences)


def _inline_math_paragraph(doc, *pieces: str) -> None:
    """A paragraph of alternating text and inline equations (``m:oMath``
    children of ``w:p``, as Word writes them): text, math, text, ..."""
    from lxml import etree

    math_ns = _NS["m"]
    paragraph = doc.add_paragraph()
    for index, piece in enumerate(pieces):
        if index % 2 == 0:
            if piece:
                paragraph.add_run(piece)
            continue
        omath = etree.SubElement(paragraph._p, f"{{{math_ns}}}oMath")
        run = etree.SubElement(omath, f"{{{math_ns}}}r")
        etree.SubElement(run, f"{{{math_ns}}}t").text = piece


def test_inline_equations_glued_to_a_word_are_unwrapped():
    """Only a tightly delimited ``$…$`` counts as math in document text, and
    "the $n$th" is not one, so the late clean-up exported DOCX's own
    delimiters. The sentence now lists the equations the parser wrote."""

    def build(doc):
        doc.add_heading("Method", level=1)
        _inline_math_paragraph(doc, "For the ", "n", "th participant, df$age_group was kept.")
        _inline_math_paragraph(doc, "Each item", "i", " was scored, as was ", "β_i=0", ".")

    parser = DocxParser(_make_docx_bytes(build))
    contents = parser.parse()
    parser.apply_segmentation(
        contents, [[entry.text] for entry in parser.assembler.entries if entry.needs_segmentation]
    )
    parser.create_content_sections(contents)
    contents.finalize_text()

    assert [s.text for s in contents.sentences] == [
        "For the nth participant, df$age_group was kept.",
        "Each itemi was scored, as was βi=0.",
    ]


def test_each_sentence_keeps_the_inline_equations_it_holds():
    """Segmentation splits a paragraph after the parser recorded its
    equations; each sentence keeps the ones it holds, so literal dollars in
    another sentence still get the tight-delimiter rule."""

    def build(doc):
        doc.add_heading("Method", level=1)
        _inline_math_paragraph(
            doc,
            "For the ",
            "n",
            "th case we stop. Each item",
            "i",
            " was scored. Pay US$ 5 per $k$th.",
        )

    parser = DocxParser(_make_docx_bytes(build))
    contents = parser.parse()
    (entry,) = [e for e in parser.assembler.entries if e.needs_segmentation and "$" in e.text]
    assert entry.inline_math == ("$n$", "$i$")
    parser.apply_segmentation(
        contents,
        [
            entry.text.split(". ") if e is entry else [e.text]
            for e in parser.assembler.entries
            if e.needs_segmentation
        ],
    )
    held = {s.text: s.inline_math for s in contents.sentences if "$" in s.text}
    assert held == {
        "For the $n$th case we stop": ("$n$",),
        "Each item$i$ was scored": ("$i$",),
        "Pay US$ 5 per $k$th.": (),
    }
    contents.finalize_text()
    assert [s.text for s in contents.sentences][-3:] == [
        "For the nth case we stop",
        "Each itemi was scored",
        "Pay US$ 5 per $k$th.",
    ]

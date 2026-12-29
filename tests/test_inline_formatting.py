"""Inline formatting (italic, bold, sub- and superscript) in the export.

``text[].formatted``, ``metadata.title_formatted`` and
``metadata.abstract_formatted`` carry the text marked up with ``<i>``, ``<b>``,
``<sub>`` and ``<sup>``; removing the tags and undoing the escapes gives the
plain text exactly. Each input route records what it reads as a styled source
and the export carries it onto the final, cleaned and split, text.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pytest

from bibr.export import export_paper_to_json
from bibr.export.models import PaperExport
from bibr.input.file import InputFile, InputFormat
from bibr.input.html_native import HtmlParser
from bibr.input.inline_styles import styled_from_xml
from bibr.input.jats_native import JatsParser
from bibr.models import PaperMetadata
from bibr.ocr.char_styles import font_name_style, page_char_styles, styled_text_in_box
from bibr.ocr.markup_styles import styled_from_ocr
from bibr.paper import Paper
from bibr.structure.pdf_parser import PDFParser
from bibr.utils.inline_markup import (
    BOLD,
    ITALIC,
    SUB,
    SUP,
    StyleAligner,
    StyledText,
    parse,
    plain_text,
    render,
    transfer,
)

# ---------------------------------------------------------------------------
# The markup
# ---------------------------------------------------------------------------


def test_render_nests_tags_and_escapes_only_three_characters():
    text = 'a<b & "c" R2'
    styles = [0, 0, 0, 0, 0, 0, ITALIC, ITALIC | BOLD, ITALIC, 0, 0, SUP]
    markup = render(text, styles)
    assert markup == 'a&lt;b &amp; <i>"<b>c</b>"</i> R<sup>2</sup>'
    assert plain_text(markup) == text
    assert parse(markup) == (text, styles)


def test_parse_tolerates_unbalanced_tags_and_stray_characters():
    assert parse("x</i>y<b>z") == ("xyz", [0, 0, BOLD])
    assert parse("a < b & c") == ("a < b & c", [0] * 9)


def test_a_space_between_two_runs_of_one_style_joins_them():
    builder = StyledText()
    builder.add("Homo", ITALIC)
    builder.add(" ")
    builder.add("sapiens", ITALIC)
    builder.add(" was ")
    builder.add("2", SUP)
    builder.add(" ")
    builder.add("3", SUP)
    assert builder.markup() == "<i>Homo sapiens</i> was <sup>2</sup> <sup>3</sup>"


def test_an_unstyled_source_gives_no_markup():
    builder = StyledText()
    builder.add("plain text")
    assert builder.markup() is None


def test_transfer_follows_repairs_and_splits():
    source = "We stud-\nied <i>Homo sapi-\nens</i> in H<sub>2</sub>O. Then <i>R</i><sup>2</sup> = .4 &amp; more."
    aligner = StyleAligner(source)
    first = aligner.transfer("We studied Homo sapiens in H2O.")
    second = aligner.transfer("Then R2 = .4 & more.")
    assert first == "We studied <i>Homo sapiens</i> in H<sub>2</sub>O."
    assert second == "Then <i>R</i><sup>2</sup> = .4 &amp; more."


def test_letters_found_all_over_another_text_carry_no_style():
    """A title without formatting is looked for in the first paragraphs, which do not hold it."""
    source = (
        "The <i>Journal</i> of Tests. Ann <b>Example</b><sup>1</sup>, Bo Sample<sup>2</sup>. "
        "<b>Background:</b> The role of pharmacists is not clear. <b>Methods:</b> We asked clinical "
        "staff about contrast. <i>Results:</i> They had media training. The safety was good, and "
        "the assessment of it <i>in vivo</i> was fair."
    )
    title = "The role of the clinical pharmacist in contrast media safety assessment"
    assert transfer(title, source) is None
    # The same words together, one of them repaired, do carry their style.
    kept = "They had media traning. The safety was good, and the assessment of it in vivo was fair."
    assert transfer(kept, source) == kept.replace("in vivo", "<i>in vivo</i>")


def test_words_found_far_apart_carry_no_style():
    gap = " 0123456789" * 8
    title = "alpha beta gamma delta"
    assert transfer(title, f"alpha{gap} beta{gap} <b>gamma</b>{gap} delta") is None
    assert transfer(title, "alpha, beta, <b>gamma</b>, delta") == "alpha beta <b>gamma</b> delta"


def test_transfer_matches_ligatures_and_dashes():
    assert transfer("the first test-retest", "the <i>ﬁrst</i> test–retest") == (
        "the <i>first</i> test-retest"
    )


def test_a_repeated_sentence_takes_its_own_copy_of_the_source():
    aligner = StyleAligner("It works. <i>It works.</i>")
    assert aligner.transfer("It works.") is None
    assert aligner.transfer("It works.") == "<i>It works.</i>"


def test_text_that_does_not_match_its_source_gets_no_formatting():
    assert transfer("Completely different words here.", "Some <i>other</i> sentence.") is None


def test_a_typeface_covering_the_whole_source_is_not_formatting():
    assert transfer("A Bold Title", "<b>A Bold Title</b>") is None
    assert transfer("A Title on Mus musculus", "<b>A Title on <i>Mus musculus</i></b>") == (
        "A Title on <i>Mus musculus</i>"
    )


# ---------------------------------------------------------------------------
# PDF text layer
# ---------------------------------------------------------------------------


def _styled_pdf(stream: str) -> bytes:
    data = stream.encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 595 842] >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /R 4 0 R /I 5 0 R /B 6 0 R >> >>"
        b" /Contents 7 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold >>",
        b"<< /Length %d >>\nstream\n" % len(data) + data + b"endstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


_STYLED_LINE = (
    "BT /R 12 Tf 72 700 Td (We studied ) Tj /I 12 Tf (Homo sapiens) Tj /R 12 Tf ( in H) Tj "
    "/R 8 Tf -3 Ts (2) Tj /R 12 Tf 0 Ts (O, ) Tj /I 12 Tf (R) Tj /R 8 Tf 5 Ts (2) Tj 0 Ts "
    "/R 12 Tf ( and ) Tj /B 12 Tf (bold) Tj /R 12 Tf (.) Tj /R 8 Tf 5 Ts (1,2) Tj 0 Ts ET\n"
    "BT /R 12 Tf 72 680 Td (A plain line follows.) Tj ET\n"
)


def _page_styles(pdf_bytes: bytes):
    import pypdfium2 as pdfium

    from bibr.ocr.native_text import _build_page_char_records

    document = pdfium.PdfDocument(pdf_bytes)
    page = document[0]
    textpage = page.get_textpage()
    try:
        return _build_page_char_records(textpage), page_char_styles(textpage)
    finally:
        textpage.close()
        page.close()
        document.close()


@pytest.mark.parametrize("indexed", [True, False])
def test_styling_a_composed_glyph_preserves_the_paragraph(indexed):
    from bibr.ocr.native_text import _IndexedRecords

    glyphs = [("V\u0307", 1.0, 1.0, False), ("O", 2.0, 1.0, False), ("2", 3.0, 1.0, False)]
    records = _IndexedRecords(glyphs) if indexed else glyphs
    styles = {(1.0, 1.0): ITALIC, (3.0, 1.0): SUB}
    assert styled_text_in_box(records, styles, 0, 0, 4, 2) == "<i>V\u0307</i>O<sub>2</sub>"


def test_text_layer_fonts_and_baselines_give_the_styles():
    records, styles = _page_styles(_styled_pdf(_STYLED_LINE))
    styled = styled_text_in_box(records, styles, 0, 0, 595, 842)
    assert styled is not None
    flat = " ".join(styled.split())
    assert "<i>Homo sapiens</i>" in flat
    assert "H<sub>2</sub>O" in flat
    assert "<i>R</i>" in flat and "<sup>2</sup>" in flat
    assert "<b>bold</b>" in flat
    assert "<sup>1,2</sup>" in flat
    assert "A plain line follows." in flat
    # Each sentence of the region gets its share.
    aligner = StyleAligner(styled)
    assert aligner.transfer("We studied Homo sapiens in H2O, R2 and bold.12") == (
        "We studied <i>Homo sapiens</i> in H<sub>2</sub>O, <i>R</i><sup>2</sup> and "
        "<b>bold</b>.<sup>12</sup>"
    )


def test_a_page_in_one_roman_font_records_no_styles():
    records, styles = _page_styles(_styled_pdf("BT /R 12 Tf 72 700 Td (Only roman text.) Tj ET\n"))
    assert styles == {}
    assert styled_text_in_box(records, styles, 0, 0, 595, 842) is None


@pytest.mark.parametrize(
    ("name", "style"),
    [
        ("Times-Roman", 0),
        ("Times-Italic", ITALIC),
        ("ABCDEF+MinionPro-It", ITALIC),
        ("ABCDEF+MinionPro-BoldIt", ITALIC | BOLD),
        ("Helvetica-Oblique", ITALIC),
        ("CMTI10", ITALIC),
        ("CMMI10", ITALIC),
        ("CMBX12", BOLD),
        ("CMR10", 0),
        ("NimbusRomNo9L-Medi", BOLD),
        ("NimbusRomNo9L-ReguItal", ITALIC),
        ("AdvOT596495f2.I", ITALIC),
        ("AdvOT596495f2.B", BOLD),
        ("AdvOT596495f2.I+fb", ITALIC),
        ("AdvOT596495f2.B+20", BOLD),
        ("AdvOT07517017+fb", 0),
        ("Arial-BoldMT", BOLD),
        ("Calibri", 0),
        ("Digit", 0),
    ],
)
def test_font_names(name, style):
    assert font_name_style(name) == style


def test_the_native_text_pass_records_the_styled_source():
    from bibr.ocr.native_text import fill_regions_from_native_text

    pdf_bytes = _styled_pdf(_STYLED_LINE)
    regions = [[{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]]
    filled = fill_regions_from_native_text(pdf_bytes, regions, min_chars=5)
    region = filled[0][0]
    assert region.get("_native_text_used")
    assert "<i>Homo sapiens</i>" in " ".join(region["_styled"].split())


def test_the_text_layer_backend_records_the_styled_source():
    from bibr.ocr.text_layer import read_text_layer

    pdf_bytes = _styled_pdf(_STYLED_LINE)
    regions = [[{"label": "text", "bbox_2d": [0, 0, 1000, 1000], "content": ""}]]
    result = read_text_layer(pdf_bytes, regions)
    region = result.layout_results[0][0]
    assert region.get("_native_text_used")
    assert "<b>bold</b>" in region["_styled"]


# ---------------------------------------------------------------------------
# OCR text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "styled"),
    [
        (
            r"We found $R^{2} = .41$ and $\chi^2(1) = 3.2$, p < .05.",
            "We found R<sup>2</sup> = .41 and χ<sup>2</sup>(1) = 3.2, p &lt; .05.",
        ),
        (r"Water is H$_{2}$O and $x_i$ here.", "Water is H<sub>2</sub>O and x<sub>i</sub> here."),
        ("This is **important** and *Homo sapiens* too.", None),
        (r"the \textit{in vivo} work", "the <i>in vivo</i> work"),
        ("E = mc<sup>2</sup> with <i>italic</i>", "E = mc<sup>2</sup> with <i>italic</i>"),
        (r"an OCR leak ^{3} in prose", "an OCR leak <sup>3</sup> in prose"),
        ("It cost $5 and then $10.", None),
        ("a file age_group and 10^6", None),
        ("Plain text only.", None),
    ],
)
def test_ocr_markers(content, styled):
    if content.startswith("This is **"):
        styled = "This is <b>important</b> and <i>Homo sapiens</i> too."
    assert styled_from_ocr(content) == styled


# ---------------------------------------------------------------------------
# PDF parser → export
# ---------------------------------------------------------------------------


def _export(contents, *, suffix=".pdf", mime="application/pdf", kind="pdf", title="A title"):
    paper = Paper(
        input_file=InputFile(
            path=Path(f"/tmp/inline{suffix}"),
            file_hash="inline-hash",
            input_format=InputFormat(
                file_extension=suffix, detected_mime_type=mime, file_type=kind
            ),
        ),
        metadata=contents.preparsed_metadata or PaperMetadata(title=title, doi=""),
        contents=contents,
    )
    payload = export_paper_to_json(paper, validate=False)
    for row in payload["text"]:
        if row["formatted"] is not None and row["text"] != "[equation]":
            assert plain_text(row["formatted"]) == row["text"]
    PaperExport.model_validate(payload)
    return payload


def _split(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if part]


def _segment(parser, contents) -> None:
    parser.apply_segmentation(
        contents,
        [_split(entry.text) for entry in parser.assembler.entries if entry.needs_segmentation],
    )


def _formatted(payload) -> dict[str, str | None]:
    return {row["text"]: row["formatted"] for row in payload["text"]}


def _region(content, bbox, *, styled=None, native=False, label="text"):
    region = {
        "index": 0,
        "label": label,
        "native_label": label,
        "content": content,
        "bbox_2d": bbox,
    }
    if native:
        region["_native_text_used"] = True
    if styled is not None:
        region["_styled"] = styled
    return region


def test_pdf_sentences_carry_text_layer_and_ocr_formatting():
    parser = PDFParser(
        [
            [
                _region("Introduction", [100, 50, 900, 80], label="paragraph_title"),
                _region(
                    "We studied Homo sapiens. The effect was small and the",
                    [100, 100, 900, 300],
                    styled="We studied <i>Homo sapiens</i>. The effect was small and the",
                    native=True,
                ),
                _region(
                    "model fit well with H2O controls.",
                    [100, 310, 900, 400],
                    styled="model fit well with H<sub>2</sub>O controls.",
                    native=True,
                ),
                _region(r"An OCR paragraph reports $R^{2} = .41$ overall.", [100, 420, 900, 500]),
                _region("A plain paragraph.", [100, 520, 900, 600]),
            ]
        ]
    )
    contents = parser.parse()
    _segment(parser, contents)
    parser.create_content_sections(contents)
    formatted = _formatted(_export(contents))
    assert formatted["We studied Homo sapiens."] == "We studied <i>Homo sapiens</i>."
    assert formatted["The effect was small and the model fit well with H2O controls."] == (
        "The effect was small and the model fit well with H<sub>2</sub>O controls."
    )
    ocr = next(text for text in formatted if text.startswith("An OCR paragraph"))
    assert formatted[ocr] is not None and "<sup>2</sup>" in formatted[ocr]
    assert formatted["A plain paragraph."] is None


def test_a_pdf_sentence_ends_after_its_raised_citation_number():
    """The PDF parser knows the formatting from the regions, across which the text is joined."""
    parser = PDFParser(
        [
            [
                _region("Introduction", [100, 50, 900, 80], label="paragraph_title"),
                _region(
                    "The groups were recruited within the",
                    [100, 100, 900, 300],
                    native=True,
                ),
                _region(
                    "same UK sites.16 Country-specific approval was given.",
                    [100, 310, 900, 400],
                    styled="same UK sites.<sup>16</sup> Country-specific approval was given.",
                    native=True,
                ),
            ]
        ]
    )
    contents = parser.parse()
    _segment(parser, contents)
    assert _formatted(_export(contents)) == {
        "The groups were recruited within the same UK sites.16": (
            "The groups were recruited within the same UK sites.<sup>16</sup>"
        ),
        "Country-specific approval was given.": None,
    }


@pytest.mark.parametrize("backend", ["native", "text-layer"])
def test_pdfium_hyphen_at_a_region_boundary_retains_text_and_styles(backend):
    """PDFium can return a line-end hyphen as STX even in a born-digital PDF."""
    from bibr.ocr.native_text import fill_regions_from_native_text
    from bibr.ocr.text_layer import read_text_layer
    from bibr.pipeline.stages.ocr import _postprocess_ocr_regions

    pdf = _styled_pdf(
        "BT /R 12 Tf 72 770 Td (The ) Tj /B 12 Tf (results) Tj /R 12 Tf ( were ) Tj "
        "/I 12 Tf (ro-) Tj ET\n"
        "BT /I 12 Tf 72 710 Td (bust) Tj /R 12 Tf ( across samples. We measured H) Tj "
        "/R 8 Tf -3 Ts (2) Tj /R 12 Tf 0 Ts (O concentrations.) Tj ET\n"
    )
    layout = [[_region("", [50, 50, 960, 90]), _region("", [50, 132, 960, 195])]]
    if backend == "native":
        pages = fill_regions_from_native_text(pdf, layout, min_chars=5)
    else:
        pages = read_text_layer(pdf, layout).layout_results
    parser = PDFParser(_postprocess_ocr_regions(pages))
    contents = parser.parse()
    _segment(parser, contents)
    contents.finalize_text()
    assert _formatted(_export(contents)) == {
        "The results were robust across samples.": "The <b>results</b> were <i>robust</i> across samples.",
        "We measured H2O concentrations.": "We measured H<sub>2</sub>O concentrations.",
    }


# ---------------------------------------------------------------------------
# Native inputs
# ---------------------------------------------------------------------------

_JATS = b"""<article xmlns:mml="http://www.w3.org/1998/Math/MathML"><front><article-meta>
<title-group><article-title>Sleep in <italic>Drosophila melanogaster</italic></article-title>
</title-group>
<abstract><p>Flies (<italic>n</italic> = 40) slept more. Effects were large.</p></abstract>
</article-meta></front><body><sec><title>Results</title>
<p>We measured CO<sub>2</sub> output in <italic>D. melanogaster</italic>. The fit was good,
<inline-formula><mml:math><mml:msup><mml:mi>R</mml:mi><mml:mn>2</mml:mn></mml:msup></mml:math>
</inline-formula> = .9, as before.<xref ref-type="bibr">1</xref> Nothing else.</p>
<fig><label>Figure 1</label><caption><p>Sleep in <bold>flies</bold>.</p></caption></fig>
</sec></body></article>"""


def test_jats_inline_markup_reaches_text_title_and_abstract():
    parser = JatsParser(_JATS)
    contents = parser.parse()
    _segment(parser, contents)
    parser.create_content_sections(contents)
    payload = _export(contents, suffix=".xml", mime="application/xml", kind="xml")
    formatted = _formatted(payload)
    assert formatted["We measured CO2 output in D. melanogaster."] == (
        "We measured CO<sub>2</sub> output in <i>D. melanogaster</i>."
    )
    fit = next(text for text in formatted if text.startswith("The fit was good"))
    assert "<i>R</i><sup>2</sup>" in formatted[fit]
    assert all(
        value is None for text, value in formatted.items() if text.startswith("Nothing else")
    )
    caption = next(text for text in formatted if text.startswith("Figure 1"))
    assert formatted[caption] == "Figure 1 Sleep in <b>flies</b>."
    assert payload["metadata"]["title_formatted"] == "Sleep in <i>Drosophila melanogaster</i>"
    assert payload["metadata"]["abstract_formatted"] == (
        "Flies (<i>n</i> = 40) slept more. Effects were large."
    )


def test_a_jats_sentence_ends_after_its_raised_citation_number():
    parser = JatsParser(
        b"<article><body><sec><title>Methods</title><p>Groups were recruited within UK sites."
        b"<sup><xref ref-type='bibr'>16</xref></sup> Country-specific approval was given in"
        b" SPSS ver.26 Armonk.</p></sec></body></article>"
    )
    contents = parser.parse()
    _segment(parser, contents)
    payload = _export(contents, suffix=".xml", mime="application/xml", kind="xml")
    assert _formatted(payload) == {
        "Groups were recruited within UK sites.16": (
            "Groups were recruited within UK sites.<sup>16</sup>"
        ),
        "Country-specific approval was given in SPSS ver.26 Armonk.": None,
    }


def test_metadata_formatting_keys_are_omitted_without_formatting():
    parser = JatsParser(
        b"<article><front><article-meta><title-group><article-title>Plain</article-title>"
        b"</title-group></article-meta></front><body><p>Text.</p></body></article>"
    )
    contents = parser.parse()
    _segment(parser, contents)
    payload = _export(contents, suffix=".xml", mime="application/xml", kind="xml")
    assert payload["metadata"]["title_formatted"] is None
    assert payload["metadata"]["abstract_formatted"] is None


def test_html_inline_markup():
    html = (
        b"<html><head><title>T</title></head><body><article><h1>A study of <em>E. coli</em></h1>"
        b"<h2>Methods</h2><p>We used <i>E. coli</i> and x<sup>2</sup> tests. <b>Bold</b> claim.</p>"
        b"<figure><img alt='x'><figcaption>Figure 1. Growth of <i>E. coli</i>.</figcaption>"
        b"</figure></article></body></html>"
    )
    parser = HtmlParser(html)
    contents = parser.parse()
    _segment(parser, contents)
    parser.create_content_sections(contents)
    payload = _export(contents, suffix=".html", mime="text/html", kind="html")
    formatted = _formatted(payload)
    assert formatted["We used E. coli and x2 tests."] == (
        "We used <i>E. coli</i> and x<sup>2</sup> tests."
    )
    assert formatted["Bold claim."] == "<b>Bold</b> claim."
    assert formatted["Figure 1. Growth of E. coli."] == "Figure 1. Growth of <i>E. coli</i>."


def test_docx_run_formatting():
    docx = pytest.importorskip("docx")
    from docx.enum.text import WD_BREAK  # noqa: F401  (import check only)

    from bibr.input.docx_native import DocxParser

    document = docx.Document()
    document.add_heading("Results", level=1)
    paragraph = document.add_paragraph("We studied ")
    paragraph.add_run("Homo sapiens").italic = True
    paragraph.add_run(" in H")
    paragraph.add_run("2").font.subscript = True
    paragraph.add_run("O with ")
    paragraph.add_run("bold").bold = True
    paragraph.add_run(" results.")
    buffer = io.BytesIO()
    document.save(buffer)
    parser = DocxParser(buffer.getvalue())
    contents = parser.parse()
    _segment(parser, contents)
    parser.create_content_sections(contents)
    payload = _export(
        contents,
        suffix=".docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        kind="docx",
    )
    assert _formatted(payload)["We studied Homo sapiens in H2O with bold results."] == (
        "We studied <i>Homo sapiens</i> in H<sub>2</sub>O with <b>bold</b> results."
    )


def test_styled_from_xml_reads_mathml_scripts_and_skips_floats():
    from lxml import etree

    p = etree.fromstring(
        b'<p xmlns:mml="http://www.w3.org/1998/Math/MathML">a '
        b"<mml:math><mml:msubsup><mml:mi>x</mml:mi><mml:mn>1</mml:mn><mml:mn>2</mml:mn>"
        b"</mml:msubsup></mml:math> b<fig><caption>cap <italic>x</italic></caption></fig> c</p>"
    )
    assert styled_from_xml(p, skip={"fig"}) == "a <i>x</i><sub>1</sub><sup>2</sup> b c"


def test_ocr_markup_preserves_digit_leading_scientific_notation():
    assert styled_from_ocr(r"p < $10^{-3}$ and $2^n$ with $3.2 \times 10^{-5}$") == (
        "p &lt; 10<sup>-3</sup> and 2<sup>n</sup> with 3.2 × 10<sup>-5</sup>"
    )
    # Plain currency amounts remain untouched.
    assert styled_from_ocr("Costs $10 to $20 per dose.") is None


def test_soft_hyphen_and_xml_comment_tail_and_font_suffix_fixes():
    from lxml import etree

    assert (
        transfer("A re\u00adport here.", "A <i>report</i> here.") == "A <i>re\u00adport</i> here."
    )
    assert font_name_style("MyFont-Init") == 0
    assert font_name_style("MyFont-Unit") == 0
    assert font_name_style("MinionPro-ItDisp") == ITALIC

    p = etree.fromstring(b"<p>Before <!-- comment --> <italic>after</italic> tail.</p>")
    assert styled_from_xml(p) == "Before  <i>after</i> tail."


def test_style_aligner_local_window_keeps_reading_order_on_repeated_sentences():
    src = "In Study 1, <i>p</i> &lt; .05 was found. In Study 2, <b>p</b> &lt; .05 was found."
    aligner = StyleAligner(src)
    # Slight edits force SequenceMatcher fallback on both sentences.
    first = aligner.transfer("In Study 1, p < 0.05 was found.")
    second = aligner.transfer("In Study 2, p < 0.05 was found.")
    assert first == "In Study 1, <i>p</i> &lt; 0.05 was found."
    assert second == "In Study 2, <b>p</b> &lt; 0.05 was found."


def test_page_char_styles_applies_text_matrix_scale_when_tf_is_unit():
    """PDFs encoding font size in Tm (with Tf=1.0) must still detect superscripts/subscripts."""
    import pypdfium2 as pdfium

    from bibr.utils.inline_markup import SUB

    # Minimal valid 1-page PDF using Tf=1 with matrix scaling (9pt base, 5.3pt sup/sub).
    stream = (
        b"BT /F1 1 Tf "
        b"9 0 0 9 72 700 Tm (R) Tj "
        b"5.3 0 0 5.3 79 704 Tm (2) Tj "
        b"9 0 0 9 85 700 Tm (= 0.42, H) Tj "
        b"5.3 0 0 5.3 128 698 Tm (2) Tj "
        b"9 0 0 9 133 700 Tm (O) Tj ET\n"
    )
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (f"5 0 obj << /Length {len(stream)} >> stream\n".encode() + stream + b"endstream endobj\n"),
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )

    doc = pdfium.PdfDocument(bytes(buf))
    try:
        tp = doc[0].get_textpage()
        styles = page_char_styles(tp)
        assert any(v & SUP for v in styles.values())
        assert any(v & SUB for v in styles.values())
    finally:
        doc.close()


def test_text_layer_table_preserves_superscripts_and_subscripts_in_html_only():
    from bibr.ocr.text_layer_tables import build_table_structure
    from bibr.utils.inline_markup import SUB

    # 2x2 table: header "Metric | R2", data "A | <. 05*" (with detached decimal & sup *).
    chars = [
        # Row 1: "Metric" (x=10..70, y=10..22) and "R2" (x=200..222, y=10..22)
        ("M", 10.0, 10.0, 20.0, 22.0),
        ("e", 20.0, 10.0, 28.0, 22.0),
        ("t", 28.0, 10.0, 34.0, 22.0),
        ("r", 34.0, 10.0, 40.0, 22.0),
        ("i", 40.0, 10.0, 44.0, 22.0),
        ("c", 44.0, 10.0, 52.0, 22.0),
        (" ", 52.0, 10.0, 60.0, 22.0),
        ("η", 200.0, 10.0, 208.0, 22.0),
        ("p", 208.0, 14.0, 213.0, 23.0),
        ("2", 213.0, 8.0, 218.0, 16.0),
        # Row 2: "A" (x=10..20, y=40..52) and "<. 05*" (x=200..246, y=40..52)
        ("A", 10.0, 40.0, 20.0, 52.0),
        (" ", 20.0, 40.0, 30.0, 52.0),
        ("<", 200.0, 40.0, 208.0, 52.0),
        (".", 208.0, 48.0, 211.0, 52.0),
        (" ", 211.0, 40.0, 217.0, 52.0),
        ("0", 217.0, 40.0, 224.0, 52.0),
        ("5", 224.0, 40.0, 231.0, 52.0),
        ("*", 231.0, 38.0, 236.0, 45.0),
    ]
    scripts = {
        (round((208.0 + 213.0) * 0.5, 2), round((14.0 + 23.0) * 0.5, 2)): SUB,
        (round((213.0 + 218.0) * 0.5, 2), round((8.0 + 16.0) * 0.5, 2)): SUP,
        (round((231.0 + 236.0) * 0.5, 2), round((38.0 + 45.0) * 0.5, 2)): SUP,
    }
    tsr_meta: dict = {}
    rebuilt = build_table_structure(chars, tsr_meta=tsr_meta, script_styles=scripts)
    assert rebuilt is not None
    # Grid stays plain text (detached decimal repaired, zero HTML tags).
    assert rebuilt.grid == [["Metric", "ηp2"], ["A", "<.05*"]]
    assert "<sup>" not in str(rebuilt.grid)
    # HTML preserves exact sub/sup tags and matches plain text when stripped.
    assert "η<sub>p</sub><sup>2</sup>" in rebuilt.html
    assert "&lt;.05<sup>*</sup>" in rebuilt.html
    assert "words_html" in tsr_meta
    assert any(h and "<sup>" in h for h in tsr_meta["words_html"])


@pytest.mark.parametrize("indexed", [True, False])
def test_styled_glyph_with_a_combining_accent_and_empty_source_record(indexed):
    from bibr.ocr.native_text import _IndexedRecords

    records = [("", 0.0, 0.0, False), ("x\u0302", 10.0, 20.0, False), ("y", 20.0, 20.0, False)]
    styled = styled_text_in_box(
        _IndexedRecords(records) if indexed else records,
        {(10.0, 20.0): ITALIC, (20.0, 20.0): BOLD},
        0,
        0,
        50,
        50,
    )
    assert styled == "<i>x\u0302</i><b>y</b>"


def test_bullet_formatting_preserves_styled_markup():
    from bibr.ocr.postprocess import format_bullet_points
    from bibr.pipeline.stages.ocr import _postprocess_ocr_regions

    blocks = [
        {
            "label": "text",
            "native_label": "text",
            "content": "- First item",
            "bbox_2d": [100, 100, 500, 120],
        },
        {
            "label": "text",
            "native_label": "text",
            "content": "H2O",
            "_styled": "H<sub>2</sub>O",
            "bbox_2d": [100, 130, 500, 150],
        },
        {
            "label": "text",
            "native_label": "text",
            "content": "- Third item",
            "bbox_2d": [100, 160, 500, 180],
        },
    ]
    formatted = format_bullet_points(blocks)
    assert formatted[1]["content"] == "- H2O"
    assert formatted[1]["_styled"] == "- H<sub>2</sub>O"

    page_regions = [
        {
            "label": "text",
            "native_label": "text",
            "content": "• n = 5",
            "_styled": "• <i>n</i> = 5",
            "bbox_2d": [100, 200, 500, 220],
        }
    ]
    _postprocess_ocr_regions([page_regions])
    assert page_regions[0]["content"] == "- n = 5"
    assert page_regions[0]["_styled"] == "- <i>n</i> = 5"

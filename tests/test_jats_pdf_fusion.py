"""Tests for JATS + PDF multimodal fusion (pairing, alignment, floats, audit, pipeline/CLI/API)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from bibr.batch.ledger import Ledger
from bibr.batch.runner import BatchOptions, build_plan
from bibr.exceptions import InputValidationError
from bibr.fusion.fuse import fuse_jats_with_pdf
from bibr.fusion.pairing import is_jats_xml_path, pair_companion_pdfs
from bibr.input.jats_native import JatsParser
from bibr.input.validate import validate_input_file
from bibr.processing_warnings import WarningCode

# ---------------------------------------------------------------------------
# Pure-Python minimal born-digital PDF 1.4 fixture builder (pypdfium2-valid)
# ---------------------------------------------------------------------------


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf(
    pages: list[dict],
    *,
    width: int = 612,
    height: int = 792,
) -> bytes:
    """Build a valid multi-page PDF 1.4 with Helvetica text, vector rects, and RGB images.

    Each item in *pages* may contain:
      - ``lines``: list of ``(x, y, font_size, text)`` (PDF bottom-left origin)
      - ``rects``: list of ``(x, y, w, h)`` filled gray rectangles (vector graphics)
      - ``images``: list of ``(x, y, w, h, rgb_tuple)`` embedded RGB raster images
    """
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")  # placeholder 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for spec in pages:
        stream_parts: list[str] = []
        xobjects: dict[str, int] = {}

        for idx, (rx, ry, rw, rh, rgb) in enumerate(spec.get("images", ())):
            img_w, img_h = 8, 8
            raw_rgb = bytes(rgb) * (img_w * img_h)
            img_obj = (
                (
                    f"<< /Type /XObject /Subtype /Image /Width {img_w} /Height {img_h} "
                    f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Length {len(raw_rgb)} >>\n"
                    f"stream\n"
                ).encode("ascii")
                + raw_rgb
                + b"\nendstream"
            )
            img_id = add_obj(img_obj)
            name = f"Im{idx}"
            xobjects[name] = img_id
            stream_parts.append(f"q {rw} 0 0 {rh} {rx} {ry} cm /{name} Do Q")

        for rx, ry, rw, rh in spec.get("rects", ()):
            stream_parts.append(f"q 0.2 0.4 0.8 rg {rx} {ry} {rw} {rh} re f Q")

        for x, y, size, text in spec.get("lines", ()):
            stream_parts.append(f"BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({_pdf_escape(text)}) Tj ET")

        content_bytes = "\n".join(stream_parts).encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(content_bytes)} >>\nstream\n".encode("ascii")
            + content_bytes
            + b"\nendstream"
        )
        xobj_dict = ""
        if xobjects:
            entries = " ".join(f"/{k} {v} 0 R" for k, v in xobjects.items())
            xobj_dict = f" /XObject << {entries} >>"
        page_obj = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {width} {height}] "
            f"/Resources << /Font << /F1 {font_id} 0 R >>{xobj_dict} >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(add_obj(page_obj))

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode(
        "ascii"
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _parse_jats(xml: bytes):
    parser = JatsParser(xml)
    contents = parser.parse()
    segs = [[e.text] for e in parser.assembler.entries if e.needs_segmentation]
    parser.apply_segmentation(contents, segs)
    parser.create_content_sections(contents)
    return contents


SAMPLE_JATS = b"""<?xml version="1.0"?>
<article article-type="research-article" xmlns:xlink="http://www.w3.org/1999/xlink">
  <front><article-meta>
    <article-id pub-id-type="doi">10.1234/fusion.2026.001</article-id>
    <title-group>
      <article-title>Effects of Experimental Sleep Restriction on Working Memory</article-title>
    </title-group>
    <contrib-group>
      <contrib contrib-type="author">
        <name><surname>Vole</surname><given-names>Ada</given-names></name>
      </contrib>
    </contrib-group>
    <abstract><p>Sleep restriction alters working memory performance across healthy adults.</p></abstract>
  </article-meta></front>
  <body>
    <sec sec-type="intro"><title>Introduction</title>
      <p>Previous experimental studies observed measurable declines in attention after sleep loss.</p>
      <fig id="f1">
        <label>Figure 1</label>
        <caption><p>Signal response across experimental trials.</p></caption>
        <graphic xlink:href="fig1.tif"/>
      </fig>
    </sec>
    <sec sec-type="results"><title>Results</title>
      <p>The intervention significantly improved recall scores (t(42) = 2.31, p = 0.049, N = 120).</p>
      <disp-formula id="eq1"><tex-math>x = 1</tex-math></disp-formula>
      <p>Secondary sensitivity analyses confirmed the primary finding across every testing site.</p>
      <table-wrap id="t1">
        <label>Table 1</label>
        <caption><p>Group outcomes by treatment arm.</p></caption>
        <graphic xlink:href="table1.tif"/>
      </table-wrap>
      <fig id="f2">
        <label>Figure 2</label>
        <caption><p>Model residuals across participant cohorts.</p></caption>
        <graphic xlink:href="fig2.tif"/>
      </fig>
    </sec>
  </body>
</article>"""


def _matching_companion_pdf(*, drift_stats: bool = False) -> bytes:
    """Two-page PDF matching SAMPLE_JATS, with raster Fig 1, vector Fig 2, and text Table 1."""
    p_str = "p = 0.051, N = 102" if drift_stats else "p = 0.049, N = 120"
    page1 = {
        "lines": [
            (72, 740, 14, "Effects of Experimental Sleep Restriction on Working Memory"),
            (72, 718, 9, "DOI: 10.1234/fusion.2026.001"),
            (
                72,
                685,
                10,
                "Sleep restriction alters working memory performance across healthy adults.",
            ),
            (72, 645, 11, "Introduction"),
            # Deliberate line-wrap hyphenation: "experi-" + "mental"
            (72, 622, 10, "Previous experi-"),
            (
                72,
                606,
                10,
                "mental studies observed measurable declines in attention after sleep loss.",
            ),
            # Caption sits directly below raster image (y=390..540)
            (90, 365, 9, "Figure 1. Signal response across experimental trials."),
        ],
        # Bright red 8x8 RGB image placed at x=100..440, y=395..555 (PDF coords)
        "images": [(100, 395, 340, 160, (220, 30, 30))],
    }
    page2 = {
        "lines": [
            (72, 740, 11, "Results"),
            (
                72,
                716,
                10,
                f"The intervention significantly improved recall scores (t(42) = 2.31, {p_str}).",
            ),
            (
                72,
                676,
                10,
                "Secondary sensitivity analyses confirmed the primary finding across every testing site.",
            ),
            # Table 1 caption + 3x3 aligned text table below it
            (72, 630, 10, "Table 1. Group outcomes by treatment arm."),
            (72, 605, 9, "Arm"),
            (250, 605, 9, "Mean"),
            (390, 605, 9, "SD"),
            (72, 585, 9, "Control"),
            (250, 585, 9, "1.20"),
            (390, 585, 9, "0.15"),
            (72, 565, 9, "Treated"),
            (250, 565, 9, "2.45"),
            (390, 565, 9, "0.22"),
            # Figure 2 vector graphic sits at y=220..360, caption below at y=190
            (90, 190, 9, "Figure 2. Model residuals across participant cohorts."),
        ],
        "rects": [(110, 225, 320, 130)],
    }
    return _build_pdf([page1, page2])


# ---------------------------------------------------------------------------
# Pairing & batch planning
# ---------------------------------------------------------------------------


class TestCompanionPdfPairing:
    @pytest.mark.parametrize(
        ("content", "accepted"),
        [
            (b"<?xml version='1.0'?><catalog><article/></catalog>", False),
            (b"<?xml version='1.0'?><!-- <article/> --><catalog/>", False),
            (b"<!DOCTYPE article><catalog/>", False),
            (b"<Article/>", False),
            (b"<article><body>", False),
            (b"<article><body></article>", False),
            (b"<pmc-articleset><article/><article/></pmc-articleset>", False),
            (b"<pmc-articleset><article/></pmc-articleset>", True),
            (b"<!-- preamble --><j:article xmlns:j='urn:jats'/>", True),
            (b"<!DOCTYPE article SYSTEM 'article.dtd'><article/>", True),
            pytest.param(
                "<article><body>Methods</body></article>".encode("utf-16"), True, id="utf16"
            ),
            pytest.param("<?xml version='1.0'?><article/>".encode("utf-16-be"), True, id="utf16be"),
        ],
    )
    def test_pairing_agrees_with_validation_for_short_xml(
        self, tmp_path: Path, content: bytes, accepted: bool
    ):
        xml, pdf = tmp_path / "study.xml", tmp_path / "study.pdf"
        xml.write_bytes(content)
        pdf.write_bytes(_build_pdf([{}]))
        try:
            valid = validate_input_file(xml, content).is_valid
        except InputValidationError:
            valid = False
        assert valid is accepted
        expected = ([xml], {xml: pdf}) if accepted else ([pdf, xml], {})
        assert pair_companion_pdfs([pdf, xml]) == expected

    @pytest.mark.parametrize(
        ("document", "pair"),
        [
            ("<article xmlns='urn:jats'><body>{}</body></article>", True),
            ("<article><body>{}<p></body></article>", False),
            (
                "<article><body><p>&alpha; <uri xlink:href='https://example.org'>site</uri>{}</p></body></article>",
                True,
            ),
            ("<book><book-body><book-part><body>{}</body></book-part></book-body></book>", True),
            (
                "<book><book-body><book-part><body>{}</body></book-part><book-part/></book-body></book>",
                False,
            ),
            ("<?xml version='1.0'?><catalog><article>{}</article></catalog>", False),
            ("<article><body></front>{}</article>", False),
            ("<!-- <article/> {} --><article/>", False),
            ("<article title='{}'/>", False),
            ("<pmc-articleset><article>{}</article></pmc-articleset>", True),
            ("<pmc-articleset><article>{}</article><article/></pmc-articleset>", False),
            (
                "<article xmlns='http://www.elsevier.com/xml/ja/dtd'><body>{}</body></article>",
                False,
            ),
        ],
    )
    @pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-32"])
    def test_pairing_requires_unambiguous_root_within_prefix(
        self, tmp_path: Path, document: str, pair: bool, encoding: str
    ):
        xml = tmp_path / "study.xml"
        xml.write_bytes(document.format("文" * 8192).encode(encoding))
        assert is_jats_xml_path(xml) is pair

    @pytest.mark.parametrize("extra", ["STUDY.XML", "STUDY.PDF"])
    def test_ambiguous_stems_keep_all_inputs(self, tmp_path: Path, extra: str):
        xml, pdf = tmp_path / "study.xml", tmp_path / "study.pdf"
        xml.write_bytes(SAMPLE_JATS)
        pdf.write_bytes(_build_pdf([{}]))
        (tmp_path / extra).write_bytes(SAMPLE_JATS if extra.endswith(".XML") else pdf.read_bytes())
        files = [pdf, tmp_path / extra, xml]
        assert pair_companion_pdfs(files) == (files, {})

    def test_pairs_same_dir_jats_and_pdf_and_ignores_non_jats_xml(self, tmp_path: Path):
        xml_a = tmp_path / "paper_a.xml"
        pdf_a = tmp_path / "paper_a.pdf"
        xml_cfg = tmp_path / "config.xml"
        pdf_cfg = tmp_path / "config.pdf"
        pdf_solo = tmp_path / "solo.pdf"
        sub = tmp_path / "nested"
        sub.mkdir()
        pdf_nested = sub / "paper_a.pdf"

        xml_a.write_bytes(SAMPLE_JATS)
        pdf_a.write_bytes(b"%PDF-1.4\n%%EOF\n")
        xml_cfg.write_bytes(b"<?xml version='1.0'?><settings><x>1</x></settings>")
        pdf_cfg.write_bytes(b"%PDF-1.4\n%%EOF\n")
        pdf_solo.write_bytes(b"%PDF-1.4\n%%EOF\n")
        pdf_nested.write_bytes(b"%PDF-1.4\n%%EOF\n")

        assert is_jats_xml_path(xml_a) is True
        assert is_jats_xml_path(xml_cfg) is False

        # Sorted order puts .pdf before .xml — pairing must still consume pdf_a.
        discovered = sorted([xml_a, pdf_a, xml_cfg, pdf_cfg, pdf_solo, pdf_nested])
        primary, companions = pair_companion_pdfs(discovered, auto_pair=True)

        assert companions == {xml_a: pdf_a}
        assert pdf_a not in primary
        assert xml_a in primary
        # Non-JATS config.xml did not consume config.pdf; nested paper_a.pdf stays separate.
        assert pdf_cfg in primary
        assert pdf_solo in primary
        assert pdf_nested in primary

        # Opting out leaves everything untouched.
        unpaired, empty_map = pair_companion_pdfs(discovered, auto_pair=False)
        assert unpaired == discovered
        assert empty_map == {}

    def test_batch_build_plan_pairs_local_and_skips_remote_or_disabled(self, tmp_path: Path):
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        xml = corpus / "study1.xml"
        pdf = corpus / "study1.pdf"
        xml.write_bytes(SAMPLE_JATS)
        pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
        out = tmp_path / "out"
        ledger = Ledger(out / "outcomes.jsonl")

        # Default local plan pairs study1.xml + study1.pdf -> single clean paper_id "study1".
        plan = build_plan(BatchOptions(inputs=[str(corpus)], out=out), ledger)
        assert len(plan.items) == 1
        assert plan.items[0].path == xml
        assert plan.items[0].paper_id == "study1"
        assert plan.items[0].companion_pdf == pdf

        # pair_pdf=False keeps both as colliding separate items.
        plan_no_pair = build_plan(
            BatchOptions(inputs=[str(corpus)], out=out, pair_pdf=False), ledger
        )
        assert len(plan_no_pair.items) == 2
        assert all(item.companion_pdf is None for item in plan_no_pair.items)

        # Remote executor does not drop the PDF.
        from bibr.batch.remote import RemoteOptions

        plan_remote = build_plan(
            BatchOptions(
                inputs=[str(corpus)],
                out=out,
                remote=RemoteOptions(serve_url="https://bibr.example.org"),
            ),
            ledger,
        )
        assert len(plan_remote.items) == 2


# ---------------------------------------------------------------------------
# Sentence grounding, figure cropping, image-only table recovery
# ---------------------------------------------------------------------------


def test_pdfium_word_break_fallback_preserves_positions_and_requires_one_exact_match():
    from bibr.fusion.align import PdfTokenIndex
    from bibr.fusion.pdf_index import PdfFusionIndex, PdfFusionPage, PdfFusionWord

    def index(words):
        page = PdfFusionPage(page=1, width_pts=600, height_pts=800, rotation=0)
        page.words = [
            PdfFusionWord(raw, 1, 0, (i * 10, 0, i * 10 + 9, 10), 12) for i, raw in enumerate(words)
        ]
        return PdfTokenIndex(PdfFusionIndex([page], {1: (600, 800)}))

    words = ["The", "experi\ufffemental", "result"]
    query = "The experimental result"
    tokens = index(words + ["Location", "still", "matches"])
    hit = tokens.align_text(query)
    assert hit is not None and hit.coverage == 1
    assert (hit.token_start, hit.token_end, hit.bbox) == (0, 3, [0, 0, 29, 10])
    assert tokens.align_text("Location still matches").token_start == 4
    assert index(words + words).align_text(query) is None
    assert index(["The", "experi", "mental", "result"]).align_text(query) is None


class TestJatsPdfMultimodalFusion:
    def test_grounds_sentences_crops_figures_and_recovers_image_only_table(self):
        contents = _parse_jats(SAMPLE_JATS)
        pdf_bytes = _matching_companion_pdf(drift_stats=False)

        report = fuse_jats_with_pdf(contents, pdf_bytes, include_figures=True)

        assert report.succeeded is True
        assert report.aborted_mismatch is False
        assert report.page_count == 2
        assert contents.page_sizes == {1: (612.0, 792.0), 2: (612.0, 792.0)}

        by_text = {s.text: s for s in contents.sentences}
        # Page 1 sentence with PDF line-wrap hyphenation ("experi-" + "mental")
        intro_sent = by_text[
            "Previous experimental studies observed measurable declines in attention after sleep loss."
        ]
        assert intro_sent.page_number == 1
        assert intro_sent.region_meta is not None
        assert intro_sent.region_meta["region_page"] == 1
        assert len(intro_sent.region_meta["bbox"]) == 4

        # Page 2 sentences + interpolated equation between them
        res_sent = by_text[
            "The intervention significantly improved recall scores (t(42) = 2.31, p = 0.049, N = 120)."
        ]
        assert res_sent.page_number == 2
        assert res_sent.region_meta is not None
        eq_sent = by_text["x = 1"]
        assert eq_sent.page_number == 2
        assert eq_sent.region_meta is None  # interpolated page only; never fabricated bbox

        # Figures: both grounded and cropped as valid PNGs
        assert report.floats.figures_grounded == 2
        assert report.floats.figures_cropped == 2
        fig1, fig2 = contents.figures
        assert fig1.page_number == 1
        assert fig1.image_b64 is not None
        assert fig1.parts[0].page_number == 1
        assert fig1.parts[0].bbox is not None
        # Decode Figure 1 crop and confirm the red raster block is inside the crop!
        crop1 = Image.open(io.BytesIO(base64.b64decode(fig1.image_b64))).convert("RGB")
        r_vals = [px[0] for px in crop1.getdata() if px[0] > 180 and px[1] < 80]
        assert len(r_vals) > 100

        assert fig2.page_number == 2
        assert fig2.image_b64 is not None
        assert fig2.parts[0].page_number == 2

        # Image-only JATS Table 1 recovered from PDF text layer!
        assert report.floats.tables_grounded == 1
        assert report.floats.tables_recovered == 1
        tbl = contents.tables[0]
        assert tbl.page_number == 2
        assert tbl.parts[0].page_number == 2
        assert tbl.parts[0].bbox is not None
        assert tbl.doubtful
        assert tbl.contents == [
            ["Arm", "Mean", "SD"],
            ["Control", "1.20", "0.15"],
            ["Treated", "2.45", "0.22"],
        ]
        recovered = [w for w in report.warnings if w.code == WarningCode.JATS_PDF_TABLE_RECOVERED]
        assert len(recovered) == 1 and "(3x3)" in recovered[0].message
        # No discrepancy warnings when XML and PDF agree!
        assert not any(w.code == WarningCode.JATS_PDF_DISCREPANCY for w in report.warnings)

    def test_a_recovered_table_without_numbers_is_not_doubtful(self):
        contents = _parse_jats(SAMPLE_JATS)
        pdf_bytes = _matching_companion_pdf()
        for number, word in {
            "1.20": "high",
            "0.15": "wide",
            "2.45": "weak",
            "0.22": "thin",
        }.items():
            assert number.encode() in pdf_bytes
            pdf_bytes = pdf_bytes.replace(number.encode(), word.encode())

        report = fuse_jats_with_pdf(contents, pdf_bytes)

        assert report.floats.tables_recovered == 1
        assert contents.tables[0].contents[1:] == [
            ["Control", "high", "wide"],
            ["Treated", "weak", "thin"],
        ]
        assert not contents.tables[0].doubtful

    def test_include_figures_false_grounds_bboxes_without_rendering_crops(self):
        contents = _parse_jats(SAMPLE_JATS)
        pdf_bytes = _matching_companion_pdf(drift_stats=False)

        report = fuse_jats_with_pdf(contents, pdf_bytes, include_figures=False)

        assert report.floats.figures_grounded == 2
        assert report.floats.figures_cropped == 0
        assert all(
            f.page_number is not None and f.parts[0].bbox is not None for f in contents.figures
        )
        assert all(f.image_b64 is None for f in contents.figures)


# ---------------------------------------------------------------------------
# Discrepancy audit & safety gates
# ---------------------------------------------------------------------------


class TestJatsPdfDiscrepanciesAndSafety:
    def test_statistical_drift_flagged_with_page_and_values(self):
        contents = _parse_jats(SAMPLE_JATS)
        pdf_bytes = _matching_companion_pdf(drift_stats=True)

        report = fuse_jats_with_pdf(contents, pdf_bytes, include_figures=False)

        assert report.succeeded is True
        disc = [w for w in report.warnings if w.code == WarningCode.JATS_PDF_DISCREPANCY]
        messages = "\n".join(w.message for w in disc)
        assert "page 2" in messages and "text_id=" not in messages
        assert "p-value" in messages and "0.049" in messages and "0.051" in messages
        assert "sample-size" in messages and "120" in messages and "102" in messages
        # t(42) = 2.31 matches in both XML and PDF — must NOT false-positive.
        assert "t-stat" not in messages

    def test_wrong_pdf_aborts_fusion_without_corrupting_jats(self):
        contents = _parse_jats(SAMPLE_JATS)
        wrong_pdf = _build_pdf(
            [
                {
                    "lines": [
                        (72, 740, 14, "Quantum Lattice Dynamics in Superconducting Alloys"),
                        (72, 718, 9, "DOI: 10.9999/completely.different.2026"),
                        (
                            72,
                            680,
                            10,
                            "Superconducting lattices exhibit topological phase transitions.",
                        ),
                    ]
                }
            ]
        )

        report = fuse_jats_with_pdf(contents, wrong_pdf, include_figures=True)

        assert report.succeeded is False
        assert report.aborted_mismatch is True
        assert any(w.code == WarningCode.JATS_PDF_MISMATCH for w in report.warnings)
        # JATS contents stay clean (no bogus page numbers or crops stamped).
        assert all(s.page_number is None for s in contents.sentences)
        assert all(f.image_b64 is None for f in contents.figures)

    def test_corrupt_companion_pdf_degrades_gracefully(self):
        contents = _parse_jats(SAMPLE_JATS)

        report = fuse_jats_with_pdf(contents, b"not-a-pdf-at-all", include_figures=True)

        assert report.succeeded is False
        assert any(w.code == WarningCode.JATS_PDF_FUSION_FAILED for w in report.warnings)
        assert len(contents.sentences) > 0


# ---------------------------------------------------------------------------
# End-to-end Pipeline, Export schema, CLI, and Python API integration
# ---------------------------------------------------------------------------


class TestFusionEndToEnd:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("suffix", [".xml", ".nxml", ".JATS"])
    async def test_pipeline_process_file_fuses_and_exports_valid_schema(
        self, tmp_path: Path, suffix: str
    ):
        from bibr.config import snapshot_settings
        from bibr.export.models import PaperExport
        from bibr.local.pipeline import LocalPipeline

        xml_path = tmp_path / f"study{suffix}"
        pdf_path = tmp_path / "study.pdf"
        xml_path.write_bytes(SAMPLE_JATS)
        pdf_path.write_bytes(_matching_companion_pdf(drift_stats=True))

        class _HermeticSegmenter:
            loaded = True

            async def segment_batch(self, texts: list[str]) -> list[list[str]]:
                return [[t] for t in texts]

        settings = snapshot_settings()
        pipeline = LocalPipeline(
            no_llm=True,
            figure_images=True,
            include_region_meta=True,
            ref_parse_strategy="off",
            settings=settings,
        )
        pipeline._resources._segmenter = _HermeticSegmenter()
        try:
            data = await pipeline.process_file(xml_path, companion_pdf=pdf_path)
        finally:
            await pipeline.aclose()

        # Validate the full export after fusion and text ID remapping.
        exported = PaperExport.model_validate(data)
        assert exported.schema_version == "13.0"
        assert exported.source.input_format == "jats"
        assert exported.extraction.ocr is None
        assert exported.extraction.pages is not None
        assert len(exported.extraction.pages) == 2

        pages_seen = {row.page_number for row in exported.text if row.page_number is not None}
        assert pages_seen == {1, 2}
        assert [(eq.latex, eq.page_number) for eq in exported.equation] == [("x = 1", 2)]
        assert all(row.text != "x = 1" for row in exported.text)
        assert exported.extraction.text_regions is not None
        assert len(exported.extraction.text_regions) >= 4

        # Figures cropped & exported as data:image/png;base64,... URIs
        assert len(exported.figure) == 2
        assert exported.figure[0].page_number == 1
        assert exported.figure[0].image is not None
        assert exported.figure[0].image.startswith("data:image/png;base64,")

        # Image-only JATS Table 1 recovered & exported
        assert len(exported.table) == 1
        assert exported.table[0].page_number == 2
        assert exported.table[0].contents == [
            ["Arm", "Mean", "SD"],
            ["Control", "1.20", "0.15"],
            ["Treated", "2.45", "0.22"],
        ]

        # Float parts exported in PDF points
        assert exported.extraction.float_parts is not None
        assert len(exported.extraction.float_parts) >= 3

        # Both recovery and statistical discrepancy warnings surface in extraction.warnings
        codes = {w.code for w in exported.extraction.warnings}
        assert WarningCode.JATS_PDF_TABLE_RECOVERED in codes
        assert WarningCode.JATS_PDF_DISCREPANCY in codes

    def test_cli_parser_accepts_pdf_and_no_pair_pdf_flags(self):
        from bibr.local.cli.parser import _build_parser

        parser = _build_parser()
        chew_args = parser.parse_args(["chew", "paper.xml", "--pdf", "paper.pdf", "--no-pair-pdf"])
        assert chew_args.companion_pdf == "paper.pdf"
        assert chew_args.no_pair_pdf is True

        batch_args = parser.parse_args(["batch", "corpus/", "--out", "out/", "--no-pair-pdf"])
        assert batch_args.no_pair_pdf is True

    @pytest.mark.asyncio
    async def test_cli_chew_directory_auto_pairs_without_stem_collision(self, tmp_path: Path):
        from bibr.local.cli.parser import _build_parser
        from bibr.local.cli.process import _run_process

        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "paper.xml").write_bytes(SAMPLE_JATS)
        (corpus / "paper.pdf").write_bytes(_matching_companion_pdf())
        out_dir = tmp_path / "out"

        parser = _build_parser()
        # With default auto-pairing, dry-run resolves to 1 paired JATS file and exits cleanly.
        args = parser.parse_args(["chew", str(corpus), "-o", str(out_dir), "--no-llm", "--dry-run"])
        await _run_process(args)

        # With --no-pair-pdf, paper.xml + paper.pdf collide on output stem and exit 2.
        args_unpaired = parser.parse_args(
            ["chew", str(corpus), "-o", str(out_dir), "--no-llm", "--dry-run", "--no-pair-pdf"]
        )
        with pytest.raises(SystemExit) as exc:
            await _run_process(args_unpaired)
        assert exc.value.code == 2

    @pytest.mark.asyncio
    async def test_api_companion_pdf_validation_and_directory_auto_pairing(self, tmp_path: Path):
        from bibr.api import achew
        from bibr.exceptions import InputFileNotFoundError

        xml_path = tmp_path / "paper.xml"
        pdf_path = tmp_path / "paper.pdf"
        xml_path.write_bytes(SAMPLE_JATS)
        pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")

        # Misuse guards fire before any model loads.
        with pytest.raises(TypeError, match="single-file"):
            await achew(tmp_path, pdf=pdf_path, no_llm=True)
        with pytest.raises(ValueError, match="JATS .xml"):
            await achew(pdf_path, pdf=pdf_path, no_llm=True)
        with pytest.raises(InputFileNotFoundError):
            await achew(xml_path, pdf=tmp_path / "missing.pdf", no_llm=True)

        # Directory batch auto-pairs paper.xml + paper.pdf into ONE FileState!
        seen_states = []

        async def fake_process_chunk(chunk, progress=None):
            for fs in chunk:
                seen_states.append(fs)
                fs.result_json = {"paper_id": fs.path.stem, "source": {"input_format": "xml"}}

        fake_pipeline = MagicMock()
        fake_pipeline.memory_mode = "balanced"
        fake_pipeline.settings = None
        fake_pipeline.process_chunk = fake_process_chunk
        fake_pipeline.aclose = AsyncMock()

        with (
            patch("bibr.local.pipeline.LocalPipeline", return_value=fake_pipeline),
            patch("bibr.api._release_heap_after_chunk", return_value=None),
            patch("bibr.api.Result", side_effect=lambda d: d),
        ):
            results = await achew(tmp_path, pair_pdf=True, mode="standard")

        assert len(results) == 1
        assert len(seen_states) == 1
        assert seen_states[0].path == xml_path
        assert seen_states[0].companion_pdf_path == pdf_path

    def test_fusion_recovers_booktabs_image_only_table_with_colspan(self):
        from tests.ocr.test_text_layer_ruling_lines import _booktabs_pdf

        xml = b"""<?xml version="1.0"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front><article-meta>
    <article-id pub-id-type="doi">10.1234/booktabs.2026</article-id>
    <title-group><article-title>Booktabs Vector Ruling Evaluation Study</article-title></title-group>
  </article-meta></front>
  <body><sec><title>Results</title>
    <p>We compare two treatment arms across accuracy metrics.</p>
    <table-wrap id="t1">
      <label>Table 1</label>
      <caption><p>Performance across treatment arms.</p></caption>
      <graphic xlink:href="table1.tif"/>
    </table-wrap>
  </sec></body>
</article>"""
        contents = _parse_jats(xml)
        pdf = _booktabs_pdf(include_paper_chrome=True)
        report = fuse_jats_with_pdf(contents, pdf, include_figures=False)

        assert report.succeeded is True
        assert report.floats.tables_recovered == 1
        tbl = contents.tables[0]
        assert '<th colspan="2">Treatment A</th>' in tbl.tbl_html
        assert '<th colspan="2">Treatment B</th>' in tbl.tbl_html
        assert tbl.header_rows == 2
        assert tbl.contents[0] == [
            "Metric",
            "Treatment A / Mean",
            "Treatment A / SD",
            "Treatment B / Mean",
            "Treatment B / SD",
        ]
        assert tbl.contents[1] == ["Accuracy", "0.92", "0.04", "0.85", "0.06"]

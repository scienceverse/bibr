"""Multi-dialect JATS/BITS/OAI-PMH/PMC-bundle conformance, security, and benchmark suite.

Runs representative publisher dialects end-to-end through validation, native
parsing, post-parse, v13 JSON export, strict Pydantic schema validation,
``validate_export``, ``.bibr`` lossless round-trip, and both evaluation
harnesses (``evaluation.jats_metrics --xml-only`` and
``evaluation.jats_import_metrics``).

Archive fixtures (``.tar.gz``, ``.tgz``, ``.zip``) are generated dynamically
at test time so no binary archives are committed to the repository
(``scripts/check_public_tree.py``).
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from bibr.exceptions import InputValidationError
from bibr.export.archive import iter_archive, write_archive_bytes
from bibr.export.archive_codec import _match_canonical_table_html
from bibr.export.json_export import build_paper_export
from bibr.export.models import PaperExport
from bibr.export.validation import validate_export
from bibr.fusion.fuse import fuse_jats_with_pdf
from bibr.fusion.pairing import pair_companion_pdfs
from bibr.input.jats_bundle import (
    ValidatedJatsDocument,
    filter_declared_supplements,
    load_local_graphic_asset,
    resolve_asset_from_map,
)
from bibr.input.jats_native import JatsParser
from bibr.input.validate import validate_input_file
from bibr.input.xml_entities import parse_xml
from bibr.local.cli.inputs import _suffix_for_stdin_payload
from bibr.pipeline.stages.post_parse import post_parse
from evaluation.jats_import_metrics import score_import_paper, summarise_import_scores
from evaluation.jats_metrics import (
    JATS_XML_ONLY_METRICS_VERSION,
    parse_oracle_xml,
    read_key,
    read_prediction,
)
from evaluation.jats_metrics import (
    main as jats_metrics_main,
)
from evaluation.jats_metrics import (
    score as jats_score,
)


def _tiny_png_bytes(color: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    img = Image.new("RGB", (32, 24), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_tar_gz(entries: dict[str, bytes], *, symlinks: dict[str, str] | None = None) -> bytes:
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:") as tf:
        for name, data in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        for link_name, target in (symlinks or {}).items():
            info = tarfile.TarInfo(name=link_name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tf.addfile(info)
    return gzip.compress(tar_buf.getvalue())


def _build_zip(entries: dict[str, bytes], *, compress: int = zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compress) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _run_full_export(
    file_name: str,
    raw_bytes: bytes,
    *,
    local_asset_dir: Path | None = None,
    no_llm: bool = False,
) -> dict:
    """Validate -> JatsParser -> simple segmentation -> post_parse -> strict v13 export."""
    vf = validate_input_file(file_name, raw_bytes)
    assert vf.is_valid, f"{file_name} failed validation: {vf}"
    artifact = vf.native_artifact
    if isinstance(artifact, ValidatedJatsDocument):
        parser = JatsParser(
            artifact.xml_bytes or raw_bytes,
            parsed_root=artifact.root,
            book_meta=artifact.book_meta,
            assets=artifact.assets or None,
            local_asset_dir=local_asset_dir if not artifact.assets else None,
        )
    else:
        parser = JatsParser(raw_bytes, parsed_root=artifact, local_asset_dir=local_asset_dir)
    contents = parser.parse()
    texts = [e.text for e in parser.assembler.entries if e.needs_segmentation]
    parser.apply_segmentation(contents, [[t] for t in texts])
    parser.create_content_sections(contents)

    from bibr.clients.skipped import SkippedLlmClient

    paper = asyncio.run(
        post_parse(
            contents=contents,
            file_name=file_name,
            file_hash=vf.file_hash or "0123456789abcdef",
            paper_id=Path(file_name).stem,
            no_llm=no_llm,
            llm_client=None if no_llm else SkippedLlmClient(),
            extract_equations=True,
        )
    )
    paper.input_file.sha256 = "a" * 64
    export = build_paper_export(paper).model_dump(mode="json")
    PaperExport.model_validate(export)
    return export


RICH_JATS_FIXTURE = b"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE article PUBLIC "-//NLM//DTD Journal Publishing DTD v2.3 20070202//EN" "journalpublishing.dtd">
<article article-type="research-article" xml:lang="en">
  <front>
    <journal-meta>
      <journal-title-group><journal-title>Journal of Empirical Tests</journal-title></journal-title-group>
      <issn pub-type="epub">2041-1723</issn>
      <publisher><publisher-name>Open Science Press</publisher-name></publisher>
    </journal-meta>
    <article-meta>
      <article-id pub-id-type="doi">10.1234/jet.2026.001</article-id>
      <article-id pub-id-type="pmid">39123456</article-id>
      <article-id pub-id-type="pmc">9876543</article-id>
      <title-group>
        <article-title>Powers of Ten and Nested Sections<xref ref-type="fn" rid="tfn1">*</xref></article-title>
        <subtitle>A Dialect Audit</subtitle>
      </title-group>
      <contrib-group>
        <contrib contrib-type="Author" corresp="yes">
          <name><surname>Ada</surname><given-names>Lovelace</given-names><suffix>Jr.</suffix></name>
          <xref ref-type="aff" rid="aff1"/>
        </contrib>
      </contrib-group>
      <contrib-group content-type="editors">
        <contrib>
          <name-alternatives>
            <name><surname>Curie</surname><given-names>Marie</given-names></name>
          </name-alternatives>
        </contrib>
      </contrib-group>
      <aff-alternatives id="aff1">
        <aff xml:lang="fr"><institution>Universite de Test</institution>, <city>Paris</city>, <country>France</country></aff>
        <aff xml:lang="en"><institution content-type="dept">Department of Informatics</institution><institution content-type="university">University of Test</institution><city>Utrecht</city><country>Netherlands</country></aff>
      </aff-alternatives>
      <author-notes>
        <corresp><email>lovelace@example.org</email></corresp>
        <fn fn-type="coi-statement">The author declares no competing financial interests.</fn>
      </author-notes>
      <pub-date pub-type="pmc-release"><year>2026</year><month>09</month><day>01</day></pub-date>
      <pub-date pub-type="epub"><year>2026</year><month>May</month><day>14</day></pub-date>
      <volume>42</volume>
      <issue>3</issue>
      <page-range>110-128</page-range>
      <product><volume>999</volume><fpage>1</fpage><lpage>500</lpage></product>
      <permissions>
        <license>
          <ali:license_ref>https://creativecommons.org/licenses/by/4.0/</ali:license_ref>
          <license-p>Open access.</license-p>
        </license>
      </permissions>
      <abstract abstract-type="graphical"><p>Graphical overview image only.</p></abstract>
      <abstract abstract-type="author-summary"><p>Lay summary for general readers.</p></abstract>
      <abstract abstract-type="standard">
        <title>Abstract</title>
        <sec><title>Background</title><p>We studied sample sizes up to n = 10<sup>6</sup> with p = 3.2 &times; 10<sup>-5</sup> and <ext-link xlink:href="https://example.org/abs">data portal</ext-link>.</p></sec>
        <sec><title>Results</title><p>Effect was significant (<italic>t</italic><sub>31</sub> = 2.45, &chi;<sup>2</sup><sub>1</sub> = 5.40, p &lt; 10<sup>-4</sup>) and &b.alpha; &gt; 0.</p></sec>
      </abstract>
      <funding-group>
        <award-group>
          <funding-source><named-content content-type="funder-name">Science Foundation</named-content><named-content content-type="funder-identifier">10.13039/501100000001</named-content></funding-source>
          <award-id>GRANT-2026-42</award-id>
        </award-group>
        <funding-statement>Supported by Science Foundation grant GRANT-2026-42.</funding-statement>
        <funding-statement>Additional support from Open Lab.</funding-statement>
      </funding-group>
    </article-meta>
  </front>
  <body>
    <sec id="s1" sec-type="intro">
      <title>Introduction<xref ref-type="fn" rid="fn1">1</xref></title>
      <p>Prior work <xref ref-type="bibr" rid="r1">[1]</xref> and <xref ref-type="bibr" rid="r2">[2]</xref> used &alpha; = 0.05 in 2010<sup><xref ref-type="bibr" rid="r1">1</xref></sup>.</p>
      <sec id="s1a">
        <title>Subtopic Alpha</title>
        <p>Nested paragraph with MathML <inline-formula><mml:math><mml:msup><mml:mn>10</mml:mn><mml:mn>-6</mml:mn></mml:msup></mml:math></inline-formula> and p = 1.5 &times; <inline-formula><mml:math><mml:msup><mml:mn>10</mml:mn><mml:mn>-7</mml:mn></mml:msup></mml:math></inline-formula>.</p>
      </sec>
    </sec>
    <sec id="s2" sec-type="methods">
      <title>Methods</title>
      <p>Code snippet and table <xref ref-type="table" rid="t1">Table 1</xref> and <xref ref-type="table" rid="t2">Table 2</xref>.</p>
      <code>def run(): return 42</code>
      <table-wrap id="t1">
        <label>Table 1</label>
        <caption><p>Simple metrics at <ext-link xlink:href="https://example.org/t1">table portal</ext-link>.</p></caption>
        <alternatives>
          <table>
            <thead><tr><th>Group</th><th>N</th><th>Mean</th></tr></thead>
            <tbody>
              <tr><td>Control</td><td>50</td><td>1.25</td></tr>
              <tr><td>Treatment</td><td>55</td><td>2.40</td></tr>
            </tbody>
          </table>
          <table>
            <thead><tr><th>Group</th><th>N</th><th>Mean</th></tr></thead>
            <tbody>
              <tr><td>Control</td><td>50</td><td>1.25</td></tr>
            </tbody>
          </table>
        </alternatives>
      </table-wrap>
      <table-wrap id="t2">
        <label>Table 2</label>
        <caption><p>Scientific p-values and cell links.</p></caption>
        <table>
          <thead><tr><th>Outcome</th><th>p-value</th><th>Link</th></tr></thead>
          <tbody>
            <tr><td>Primary</td><td>2.1 &times; 10<sup>-5</sup></td><td><ext-link xlink:href="https://example.org/cell">repo</ext-link></td></tr>
          </tbody>
        </table>
      </table-wrap>
    </sec>
    <sec id="s3" sec-type="discussion">
      <title>SUMMARY</title>
      <p>This concluding summary must never steal abstract classification.</p>
    </sec>
  </body>
  <back>
    <notes notes-type="data-availability">
      <title>Resource Sharing</title>
      <p>All code and datasets are deposited at https://example.org/dataset.</p>
    </notes>
    <app-group>
      <app id="app1">
        <title>Appendix A Supplementary Derivation</title>
        <sec id="app1a">
          <title>A.1 Proof Details</title>
          <p>Appendix subsection keeps Appendix A as its parent.</p>
        </sec>
      </app>
    </app-group>
    <fn-group>
      <fn id="fn1"><label>1</label><p>Footnote link <ext-link xlink:href="https://example.org/fn">details</ext-link>.</p></fn>
    </fn-group>
    <ref-list>
      <title>References</title>
      <ref id="r1">
        <element-citation publication-type="book">
          <person-group person-group-type="allauthors">
            <name><surname>Knuth</surname><given-names>Donald</given-names><suffix>Jr.</suffix></name>
          </person-group>
          <year>1997</year>
          <source>The Art of Computer Programming</source>
          <series>Classic Texts</series>
          <publisher-name>Addison-Wesley</publisher-name>
          <date-in-citation content-type="access-date"><year>2026</year></date-in-citation>
        </element-citation>
      </ref>
      <ref id="r2">
        <element-citation publication-type="journal">
          <person-group person-group-type="author">
            <name><surname>Smith</surname><given-names>Jane</given-names></name>
          </person-group>
          <year>2024</year>
          <article-title>First Work</article-title>
          <conf-name>Proc Test Conf</conf-name>
          <page-range>10-25</page-range>
          <ext-link ext-link-type="doi" xlink:href="https://doi.org/10.5555/first">10.5555/first</ext-link>
        </element-citation>
        <element-citation publication-type="journal">
          <person-group person-group-type="author">
            <name><surname>Jones</surname><given-names>Pat</given-names></name>
          </person-group>
          <year>2025</year>
          <part-title>Second Work in Same Ref</part-title>
          <source>Test Journal</source>
        </element-citation>
      </ref>
    </ref-list>
  </back>
  <sub-article article-type="public-review" id="sa1">
    <front-stub><title-group><article-title>Public Review 1</article-title></title-group></front-stub>
    <body>
      <sec><title>Strengths</title><p>Clear methodology.</p></sec>
      <response response-type="rebuttal" id="sa1-resp">
        <front-stub><title-group><article-title>Author Rebuttal</article-title></title-group></front-stub>
        <body><p>Thank you for the feedback.</p></body>
      </response>
    </body>
  </sub-article>
</article>
"""


class TestInputDialectsAndSecurity:
    @pytest.mark.parametrize("ext", [".xml", ".nxml", ".jats"])
    def test_suffix_equivalence_and_null_ocr(self, ext: str):
        export = _run_full_export(f"paper{ext}", RICH_JATS_FIXTURE)
        assert export["source"]["input_format"] == "jats"
        assert export["extraction"]["ocr"] is None
        assert export["metadata"]["doi"] == "10.1234/jet.2026.001"
        assert export["metadata"]["title"] == "Powers of Ten and Nested Sections: A Dialect Audit"
        assert export["metadata"]["license"] == "https://creativecommons.org/licenses/by/4.0/"

    def test_doctype_less_undeclared_xlink_and_utf16(self):
        xml_str = (
            '<?xml version="1.0" encoding="UTF-16"?>'
            "<article><front><article-meta><title-group><article-title>UTF16</article-title>"
            '</title-group></article-meta></front><body><p><ext-link xlink:href="https://example.org/u16">'
            "link</ext-link></p></body></article>"
        )
        raw = xml_str.encode("utf-16")
        root = parse_xml(raw)
        ext = next(el for el in root.iter() if el.tag.endswith("ext-link"))
        assert ext.get("{http://www.w3.org/1999/xlink}href") == "https://example.org/u16"

    def test_nlm_doctype_with_entity_after_undeclared_xlink_recovers_href(self):
        # An entity (&alpha;) after an
        # undeclared xlink:href under an external DOCTYPE used to parse silently
        # and drop every xlink attribute!
        raw = (
            b'<!DOCTYPE article PUBLIC "-//NLM//DTD Journal Publishing DTD v2.3 20070202//EN" '
            b'"journalpublishing.dtd">'
            b"<article><body><p>"
            b'<ext-link xlink:href="https://example.org/kept">site</ext-link> &alpha; &b.Delta;'
            b"</p></body></article>"
        )
        root = parse_xml(raw)
        ext = next(el for el in root.iter() if el.tag.endswith("ext-link"))
        assert ext.get("{http://www.w3.org/1999/xlink}href") == "https://example.org/kept"
        assert "α" in "".join(root.itertext())
        assert "\U0001d6ab" in "".join(root.itertext())

    def test_bits_book_part_wrapper_keeps_parent_book_meta_separate(self):
        bits = b"""<?xml version="1.0"?>
        <book-part-wrapper xmlns:xlink="http://www.w3.org/1999/xlink">
          <book-meta>
            <book-id pub-id-type="doi">10.1000/parent-book</book-id>
            <book-title-group><book-title>Handbook of Testing</book-title></book-title-group>
            <publisher><publisher-name>Book House</publisher-name></publisher>
            <pub-date pub-type="ppub"><year>2025</year></pub-date>
          </book-meta>
          <book-part book-part-type="chapter">
            <book-part-meta>
              <book-part-id pub-id-type="doi">10.1000/chapter-03</book-part-id>
              <title-group><title>Chapter Three</title></title-group>
              <contrib-group>
                <contrib contrib-type="author">
                  <name><surname>Turing</surname><given-names>Alan</given-names></name>
                </contrib>
              </contrib-group>
              <abstract><p>Chapter summary text.</p></abstract>
            </book-part-meta>
            <body><sec><title>Overview</title><p>Chapter body sentence.</p></sec></body>
          </book-part>
        </book-part-wrapper>"""
        export = _run_full_export("chapter3.xml", bits)
        assert export["source"]["input_format"] == "jats"
        assert export["metadata"]["doi"] == "10.1000/chapter-03"
        assert export["metadata"]["title"] == "Chapter Three"
        assert export["metadata"]["journal"] == "Handbook of Testing"
        assert export["metadata"]["publisher"] == "Book House"
        assert export["metadata"]["published"] == "2025"
        assert [a["family"] for a in export["author"]] == ["Turing"]

    def test_oai_pmh_single_record_unwraps_and_invalid_oai_rejected(self):
        oai_ok = (
            b'<?xml version="1.0"?><OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">'
            b"<GetRecord><record><header><identifier>oai:test:1</identifier></header>"
            b"<metadata>"
            + RICH_JATS_FIXTURE.split(b"\n", 2)[2]
            + b"</metadata></record></GetRecord></OAI-PMH>"
        )
        export = _run_full_export("oai.xml", oai_ok)
        assert export["metadata"]["doi"] == "10.1234/jet.2026.001"

        oai_deleted = (
            b'<OAI-PMH><GetRecord><record><header status="deleted"/></record></GetRecord></OAI-PMH>'
        )
        with pytest.raises(InputValidationError, match="deleted"):
            validate_input_file("del.xml", oai_deleted)

        oai_list = b"<OAI-PMH><ListRecords><record/></ListRecords></OAI-PMH>"
        with pytest.raises(InputValidationError, match="ListRecords"):
            validate_input_file("list.xml", oai_list)

    def test_negative_rejections_elsevier_non_jats_generic_zip(self):
        elsevier = (
            b'<?xml version="1.0"?>'
            b'<article xmlns="http://www.elsevier.com/xml/ja/dtd"><head><title>X</title></head></article>'
        )
        with pytest.raises(InputValidationError, match="Elsevier"):
            validate_input_file("els.xml", elsevier)

        non_jats_article = b"<article><item><heading>Not JATS</heading></item></article>"
        with pytest.raises(InputValidationError, match="does not contain JATS"):
            validate_input_file("other.xml", non_jats_article)

        generic_zip = _build_zip({"readme.txt": b"hello world"})
        with pytest.raises(InputValidationError, match="explicitly unsupported"):
            validate_input_file("generic.zip", generic_zip)

        docx_as_zip = _build_zip({"word/document.xml": b"<document/>", "a.xml": RICH_JATS_FIXTURE})
        with pytest.raises(InputValidationError, match="explicitly unsupported"):
            validate_input_file("spoof.zip", docx_as_zip)

    def test_stdin_short_jats_with_body_routes_to_xml_not_html(self):
        short_jats = b"<article><body><p>Short JATS.</p></body></article>"
        assert _suffix_for_stdin_payload(short_jats) == ".xml"

    def test_pmc_tar_gz_and_zip_bundles_load_images_and_reject_attacks(self):
        png = _tiny_png_bytes()
        xml_with_fig = b"""<?xml version="1.0"?>
        <article xmlns:xlink="http://www.w3.org/1999/xlink">
          <front><article-meta><title-group><article-title>Bundle Paper</article-title></title-group></article-meta></front>
          <body><sec><title>Results</title>
            <fig id="f1"><label>Figure 1</label><caption><p>Bundled plot.</p></caption>
              <graphic xlink:href="fig1"/></fig>
          </sec></body>
        </article>"""
        tgz = _build_tar_gz({"PMC123/PMC123.nxml": xml_with_fig, "PMC123/fig1.png": png})
        exp_tgz = _run_full_export("PMC123.tar.gz", tgz)
        assert exp_tgz["source"]["input_format"] == "jats"
        assert exp_tgz["figure"][0]["image"].startswith("data:image/png;base64,")

        zbundle = _build_zip({"PMC123/PMC123.nxml": xml_with_fig, "PMC123/fig1.png": png})
        exp_zip = _run_full_export("PMC123.zip", zbundle)
        assert exp_zip["source"]["input_format"] == "jats"
        assert exp_zip["figure"][0]["image"].startswith("data:image/png;base64,")

        # Attack 1: path traversal in tar.gz
        bad_trav = _build_tar_gz({"../escape.nxml": xml_with_fig})
        assert validate_input_file("trav.tar.gz", bad_trav).is_corrupted is True

        # Attack 2: symlink in tar.gz
        bad_sym = _build_tar_gz({"a.nxml": xml_with_fig}, symlinks={"fig1.png": "/etc/passwd"})
        assert validate_input_file("sym.tar.gz", bad_sym).is_corrupted is True

        # Attack 3: nested archive in tar.gz
        bad_nested = _build_tar_gz({"a.nxml": xml_with_fig, "inner.zip": b"PK\x03\x04"})
        assert validate_input_file("nested.tar.gz", bad_nested).is_corrupted is True

        # Attack 4: SVG spoof refused as figure image
        svg_tgz = _build_tar_gz(
            {"PMC123/PMC123.nxml": xml_with_fig, "PMC123/fig1.png": b'<?xml version="1.0"?><svg/>'}
        )
        exp_svg = _run_full_export("svg.tar.gz", svg_tgz)
        assert exp_svg["figure"][0]["image"] is None

    def test_local_pmc_folder_images_symlinks_and_supplement_exclusion(self, tmp_path: Path):
        png = _tiny_png_bytes()
        (tmp_path / "plot1.png").write_bytes(png)
        secret = tmp_path / "outside.png"
        secret.write_bytes(png)
        sym = tmp_path / "evil.png"
        sym.symlink_to(secret)
        (tmp_path / "spoof.png").write_bytes(b'<?xml version="1.0"?><svg/>')

        assert load_local_graphic_asset(tmp_path, "plot1", remaining_budget=1024 * 1024) == png
        assert load_local_graphic_asset(tmp_path, "evil.png", remaining_budget=1024 * 1024) is None
        for bad in ("/plot1.png", "file:plot1.png", "C:/plot1.png", "https://invalid/plot1.png"):
            assert load_local_graphic_asset(tmp_path, bad, remaining_budget=1024 * 1024) is None
        assert (
            load_local_graphic_asset(tmp_path, "../outside.png", remaining_budget=1024 * 1024)
            is None
        )
        assert load_local_graphic_asset(tmp_path, "spoof.png", remaining_budget=1024 * 1024) is None

        # Supplement files declared in XML are skipped during directory discovery,
        # while the article's same-stem companion PDF is preserved for pairing.
        xml = (
            b'<?xml version="1.0"?><article xmlns:xlink="http://www.w3.org/1999/xlink">'
            b"<front><article-meta><title-group><article-title>T</article-title></title-group></article-meta></front>"
            b'<body><supplementary-material xlink:href="Table_S1.docx"/>'
            b'<supplementary-material xlink:href="Supp_Appendix.pdf"/></body></article>'
        )
        xml_p = tmp_path / "PMC999.nxml"
        comp_pdf = tmp_path / "PMC999.pdf"
        supp_docx = tmp_path / "Table_S1.docx"
        supp_pdf = tmp_path / "Supp_Appendix.pdf"
        xml_p.write_bytes(xml)
        comp_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
        supp_docx.write_bytes(b"PK\x03\x04")
        supp_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

        filtered = filter_declared_supplements([xml_p, comp_pdf, supp_docx, supp_pdf])
        assert filtered == [xml_p, comp_pdf]
        primaries, comp_map = pair_companion_pdfs(filtered)
        assert primaries == [xml_p]
        assert comp_map == {xml_p: comp_pdf}


class TestRichDialectFidelityAndBenchmarks:
    def test_rich_fixture_end_to_end_fidelity_and_bibr_roundtrip(self, tmp_path: Path):
        export = _run_full_export("rich.nxml", RICH_JATS_FIXTURE)

        # 1. Validation & schema clean, zero double-raising
        issues = validate_export(export)
        assert [i.code for i in issues if i.severity == "error"] == []
        assert "VAL_INLINE_FORMATTING" not in {i.code for i in issues}

        # 2. Abstract parity & native ABSTRACT section (no SUMMARY hijack)
        sections = export["section"]
        abs_secs = [s for s in sections if s["section_type"] == "abstract"]
        assert len(abs_secs) == 1
        abs_rows = [r for r in export["text"] if r["kind"] == "abstract"]
        assert len(abs_rows) >= 2
        assert "Background:" in export["metadata"]["abstract"]
        assert "Results:" in export["metadata"]["abstract"]
        assert " ".join(r["text"] for r in abs_rows) == export["metadata"]["abstract"]
        summary_sec = next(s for s in sections if s["header"] == "SUMMARY")
        assert summary_sec["section_type"] == "discussion"

        # 3. Hierarchy & appendix nesting & declared statement types
        by_header = {s["header"]: s for s in sections}
        by_id = {s["section_id"]: s for s in sections}
        assert by_header["Introduction"]["header"] == "Introduction"  # footnote marker excluded
        assert by_id[by_header["Subtopic Alpha"]["parent_section_id"]]["header"] == "Introduction"
        assert (
            by_id[by_header["A.1 Proof Details"]["parent_section_id"]]["header"]
            == "Appendix A Supplementary Derivation"
        )
        assert by_header["Resource Sharing"]["section_type"] == "data_availability"
        assert export["metadata"]["data_availability"] is not None
        assert export["metadata"]["coi_statement"] is not None
        assert "no competing financial interests" in export["metadata"]["coi_statement"]

        # 4. Direct-child volume/issue/page-range (NOT <product>'s 999 / 1-500)
        assert export["metadata"]["volume"] == "42"
        assert export["metadata"]["issue"] == "3"
        assert export["metadata"]["first_page"] == "110"
        assert export["metadata"]["last_page"] == "128"
        assert export["metadata"]["published"] == "2026-05-14"

        # 5. Authors, suffix, <aff-alternatives>, structured affiliation, editor <name-alternatives>
        assert export["author"][0]["family"] == "Ada"
        assert export["author"][0]["suffix"] == "Jr."
        assert export["author"][0]["email"] == "lovelace@example.org"
        assert any(
            a["institution"] == "University of Test"
            and a["department"] == "Department of Informatics"
            and a["city"] == "Utrecht"
            and a["country"] == "Netherlands"
            for a in export["affiliation"]
        )
        assert any(c["family"] == "Curie" for c in export["contributor"])

        # 6. Powers of 10 (signed & unsigned), subscript df, abstract stats
        stats = export["stat"]
        assert any(s["lhs"] == "n" and s["rhs"] == "10⁶" for s in stats)
        assert any(s["lhs"] == "p" and "10⁻⁵" in s["rhs"] for s in stats)
        assert any(s["lhs"] == "p" and "10⁻⁷" in s["rhs"] for s in stats)
        assert any(s["lhs"] == "t" and s["df"] == "31" and s["rhs"] == "2.45" for s in stats)
        assert any("χ" in s["lhs"] and s["df"] == "1" and s["rhs"] == "5.40" for s in stats)

        # 7. Tables: <alternatives> dedup, canonical .bibr HTML dedup on Table 1, power in Table 2
        assert len(export["table"]) == 2
        t1, t2 = export["table"]
        assert len(t1["contents"]) == 3  # 1 header + 2 rows (NOT 4 rows from duplicate alternative)
        assert _match_canonical_table_html(t1["html"], t1["contents"]) == 0
        assert "10⁻⁵" in t2["contents"][1][1]
        assert "10<sup>-5</sup>" in t2["html"]
        assert "10<sup>⁻⁵</sup>" not in t2["html"]

        # 8. URLs from abstract, caption, table cell, and footnote
        urls = {u["href"] for u in export["url"]}
        assert {
            "https://example.org/abs",
            "https://example.org/t1",
            "https://example.org/cell",
            "https://example.org/fn",
        } <= urls

        # 9. References: book title promoted, access year excluded, multi-citation <ref> kept
        bibs = export["bib"]
        assert len(bibs) == 3
        assert bibs[0]["title"] == "The Art of Computer Programming"
        assert bibs[0]["year"] == 1997
        assert bibs[0]["series"] == "Classic Texts"
        assert bibs[1]["title"] == "First Work"
        assert bibs[1]["container"] == "Proc Test Conf"
        assert bibs[1]["first_page"] == "10" and bibs[1]["last_page"] == "25"
        assert bibs[1]["doi"] == "10.5555/first"
        assert bibs[2]["title"] == "Second Work in Same Ref"

        # 10. Nested peer reviews without paragraph duplication
        assert len(export["review"]) == 2
        assert {r["review_type"] for r in export["review"]} == {"referee_report", "author_response"}
        rev1_id = next(
            r["review_id"] for r in export["review"] if r["review_type"] == "referee_report"
        )
        rev1_texts = [t["text"] for t in export["review_text"] if t["review_id"] == rev1_id]
        assert rev1_texts == ["Strengths", "Clear methodology."]

        # 11. Lossless .bibr archive round-trip (with full SHA-256 verify)
        arch_path = tmp_path / "rich.bibr"
        arch_path.write_bytes(write_archive_bytes([export], profile="full"))
        restored = list(iter_archive(arch_path, verify=True))
        assert restored == [export]

        # 12. Independent evaluation harnesses score cleanly
        asked = read_key(parse_oracle_xml(RICH_JATS_FIXTURE), "")
        given = read_prediction(export, None, asked)
        scores = jats_score(asked, given)
        assert scores["p_power"][0] == scores["p_power"][2] and scores["p_power"][2] >= 3
        assert scores["stf_data"][0] == 1
        assert scores["stf_coi"][0] == 1

        imp = score_import_paper(RICH_JATS_FIXTURE, export)
        assert imp["schema_ok"] is True
        assert imp["abstract"]["row_parity"] is True
        assert imp["abstract"]["formatted_parity"] is True
        assert imp["tree"]["parent_right"] == imp["tree"]["found"]
        assert imp["counts"]["stat_exact_spans"] == imp["counts"]["stat"] == 7
        assert imp["counts"]["double_raised_text"] == 0
        assert imp["counts"]["double_raised_tables"] == 0
        assert imp["counts"]["canonical_table_html"] >= 1
        assert imp["archive"]["exact_roundtrip"] is True

    def test_cals_spanspec_and_xml_only_benchmark_cli(self, tmp_path: Path):
        cals_xml = b"""<?xml version="1.0"?>
        <article>
          <front><article-meta><title-group><article-title>CALS Test</article-title></title-group></article-meta></front>
          <body>
            <sec><title>Results</title>
              <p>See Table 1.</p>
              <table-wrap id="t1">
                <label>Table 1</label>
                <caption><p>CALS spanspec table.</p></caption>
                <tgroup cols="3">
                  <colspec colnum="1" colname="c1"/>
                  <colspec colnum="2" colname="c2"/>
                  <colspec colnum="3" colname="c3"/>
                  <spanspec spanname="s23" namest="c2" nameend="c3"/>
                  <thead>
                    <row><entry colname="c1">Metric</entry><entry spanname="s23">Scores</entry></row>
                    <row><entry colname="c1">Name</entry><entry colname="c2">A</entry><entry colname="c3">B</entry></row>
                  </thead>
                  <tbody>
                    <row><entry colname="c1">Acc</entry><entry colname="c2">91.2</entry><entry colname="c3">94.8</entry></row>
                  </tbody>
                </tgroup>
              </table-wrap>
            </sec>
          </body>
        </article>"""
        export = _run_full_export("cals.jats", cals_xml)
        assert export["table"][0]["contents"] == [
            ["Metric / Name", "Scores / A", "Scores / B"],
            ["Acc", "91.2", "94.8"],
        ]

        raw_dir = tmp_path / "raw"
        pred_dir = tmp_path / "pred"
        raw_dir.mkdir()
        pred_dir.mkdir()
        (raw_dir / "cals.jats").write_bytes(cals_xml)
        (pred_dir / "cals.json").write_text(json.dumps(export), encoding="utf-8")
        out_json = tmp_path / "scores.json"
        rc = jats_metrics_main([str(raw_dir), str(pred_dir), str(out_json), "--xml-only"])
        assert rc == 0
        report = json.loads(out_json.read_text(encoding="utf-8"))
        assert report["metric_family"] == "jats_xml_only"
        assert report["jats_xml_only_metrics_version"] == JATS_XML_ONLY_METRICS_VERSION
        assert report["per_paper"]["cals"]["tab_num"][0] == 2

        summary = summarise_import_scores({"cals": score_import_paper(cals_xml, export)})
        assert summary["schema_pass_rate"] == 1.0
        assert summary["archive_exact_roundtrip_rate"] == 1.0

    def test_pmc4383902_no_lost_summary_and_exact_tree_and_abstract_parity(self):
        pmc_path = Path("tests/fixtures/jats/PMC4383902.xml")
        raw = pmc_path.read_bytes()
        export = _run_full_export(pmc_path.name, raw)

        asked = read_key(parse_oracle_xml(raw), "")
        given = read_prediction(export, None, asked)
        scores = jats_score(asked, given)
        # Previously PMC4383902 lost its concluding SUMMARY heading ([29, 31, 30, 29]).
        assert scores["heading"][0] == scores["heading"][2]

        imp = score_import_paper(raw, export)
        assert imp["schema_ok"] is True
        assert imp["abstract"]["section_count"] == 1
        assert imp["abstract"]["row_parity"] is True
        assert imp["abstract"]["formatted_parity"] is True
        assert imp["tree"]["parent_right"] == imp["tree"]["found"]
        assert imp["archive"]["exact_roundtrip"] is True

    def test_abstract_with_embedded_fig_and_table_keeps_prose_clean(self):
        xml = b"""<?xml version="1.0"?>
        <article xmlns:xlink="http://www.w3.org/1999/xlink">
          <front><article-meta>
            <title-group><article-title>Float In Abstract</article-title></title-group>
            <abstract>
              <p>Main finding holds strongly.</p>
              <fig id="af1"><label>Figure 1</label><caption><p>Graphical chart.</p></caption><graphic xlink:href="a.png"/></fig>
              <table-wrap id="at1"><label>Table 1</label><caption><p>Summary table.</p></caption>
                <table><thead><tr><th>K</th><th>V</th></tr></thead><tbody><tr><td>x</td><td>9</td></tr></tbody></table>
              </table-wrap>
            </abstract>
          </article-meta></front>
          <body><sec><title>Introduction</title><p>Body text.</p></sec></body>
        </article>"""
        export = _run_full_export("abs_float.xml", xml)
        assert export["metadata"]["abstract"] == "Main finding holds strongly."
        assert len(export["figure"]) == 1
        assert len(export["table"]) == 1
        abs_rows = [r["text"] for r in export["text"] if r["kind"] == "abstract"]
        assert abs_rows == ["Main finding holds strongly."]

    def test_body_reflist_in_methods_and_competing_empty_references_heading(self):
        # 1. Nested <ref-list> inside substantive Methods <sec> must NOT retype Methods.
        xml_methods = b"""<?xml version="1.0"?>
        <article>
          <front><article-meta><title-group><article-title>Nested Ref</article-title></title-group></article-meta></front>
          <body>
            <sec id="m1" sec-type="methods">
              <title>Methods</title>
              <p>Substantive methods prose stays under Methods.</p>
              <ref-list><title>Protocol Refs</title>
                <ref id="r1"><element-citation publication-type="journal">
                  <article-title>Protocol</article-title><source>J Prot</source><year>2022</year>
                </element-citation></ref>
              </ref-list>
            </sec>
          </body>
        </article>"""
        exp_m = _run_full_export("nested_ref.xml", xml_methods)
        by_h = {s["header"]: s for s in exp_m["section"]}
        assert by_h["Methods"]["section_type"] == "method"
        assert by_h["Protocol Refs"]["section_type"] == "references"
        assert by_h["Protocol Refs"]["parent_section_id"] == by_h["Methods"]["section_id"]

        # 2. Empty body "References" heading before Results/Discussion must NOT beat <back><ref-list>.
        xml_compete = b"""<?xml version="1.0"?>
        <article>
          <front><article-meta><title-group><article-title>Compete</article-title></title-group></article-meta></front>
          <body>
            <sec><title>References</title></sec>
            <sec><title>Methods</title><p>Method text.</p></sec>
            <sec><title>Results</title><p>Result text.</p></sec>
          </body>
          <back>
            <ref-list><title>Bibliography</title>
              <ref id="r1"><element-citation publication-type="journal">
                <article-title>Real Ref</article-title><source>Nature</source><year>2024</year>
              </element-citation></ref>
            </ref-list>
          </back>
        </article>"""
        exp_c = _run_full_export("compete.xml", xml_compete)
        bib_sec = next(s for s in exp_c["section"] if s["header"] == "Bibliography")
        assert bib_sec["section_type"] == "references"
        assert len(exp_c["bib"]) == 1

    def test_front_notes_missing_blocks_unresolved_aff_and_webpage_source(self):
        xml = b"""<?xml version="1.0"?>
        <article>
          <front>
            <article-meta>
              <title-group><article-title>Blocks And Edge Cases</article-title></title-group>
              <contrib-group>
                <contrib contrib-type="author">
                  <name><surname>Solo</surname><given-names>Han</given-names></name>
                  <xref ref-type="aff" rid="missing_aff"/>
                </contrib>
                <aff id="unclaimed">Should Not Attach</aff>
              </contrib-group>
            </article-meta>
            <notes notes-type="data-availability"><p>Front-level data note at https://example.org/frontdata.</p></notes>
          </front>
          <body>
            <sec><title>Methods</title>
              <array><tbody><tr><td>K</td><td>1</td></tr><tr><td>M</td><td>2</td></tr></tbody></array>
              <speech><speaker>Host</speaker><p>Welcome to the study.</p></speech>
              <verse-group><verse-line>Line one</verse-line><verse-line>Line two</verse-line></verse-group>
              <chem-struct-wrap><label>Scheme 1</label><p>H2O synthesis.</p></chem-struct-wrap>
            </sec>
          </body>
          <back>
            <ref-list>
              <ref id="r1"><element-citation publication-type="webpage">
                <source>Example Documentation Portal</source><year>2025</year>
              </element-citation></ref>
            </ref-list>
          </back>
        </article>"""
        export = _run_full_export("edge_blocks.xml", xml)
        # Explicit unresolved aff rid blocks unclaimed fallback.
        assert export["affiliation"] == []
        # <front><notes notes-type="data-availability"> captured.
        assert export["metadata"]["data_availability"] is not None
        assert "frontdata" in export["metadata"]["data_availability"]
        # <array> became a table; <speech>, <verse-group>, <chem-struct-wrap> preserved.
        assert len(export["table"]) == 1
        body_blob = " ".join(r["text"] for r in export["text"])
        assert "Host: Welcome to the study." in body_blob
        assert "Line one" in body_blob and "Line two" in body_blob
        assert "H2O synthesis." in body_blob
        # webpage <source> stays container, NOT promoted to title.
        assert export["bib"][0]["container"] == "Example Documentation Portal"
        assert export["bib"][0]["title"] is None

    def test_research_integrity_per_row_structured_affiliation_merge(self):
        from bibr.extract.research_integrity import _apply_affiliation_rules
        from bibr.models import Affiliation, PaperAuthor, PaperMetadata

        meta = PaperMetadata(
            doi="10.1/test",
            title="T",
            authors=[
                PaperAuthor(
                    author_id=1,
                    given="A",
                    family="One",
                    affiliation="University of Test, Utrecht, Netherlands",
                ),
                PaperAuthor(
                    author_id=2,
                    given="B",
                    family="Two",
                    affiliation="Department of Biology, Stanford University, Stanford, USA",
                ),
            ],
            affiliations=[
                Affiliation(
                    text="University of Test, Utrecht, Netherlands",
                    institution="University of Test",
                    city="Utrecht",
                    country="Netherlands",
                    author_ids=[1],
                )
            ],
        )
        changed = _apply_affiliation_rules(
            meta,
            [
                "University of Test, Utrecht, Netherlands",
                "Department of Biology, Stanford University, Stanford, USA",
            ],
            [[1], [2]],
            native_xml=True,
        )
        assert changed is True
        by_text = {a.text: a for a in meta.affiliations}
        assert (
            by_text["University of Test, Utrecht, Netherlands"].institution == "University of Test"
        )
        stanford = by_text["Department of Biology, Stanford University, Stanford, USA"]
        assert stanford.institution is not None or stanford.country is not None

    def test_fusion_preserves_native_figure_and_rolls_back_on_error(self, monkeypatch):
        from bibr.fusion import fuse as fuse_mod

        png_b64 = base64.b64encode(_tiny_png_bytes((10, 200, 10))).decode("ascii")
        xml = b"""<?xml version="1.0"?>
        <article xmlns:xlink="http://www.w3.org/1999/xlink">
          <front><article-meta><title-group><article-title>Rollback Test</article-title></title-group></article-meta></front>
          <body><sec><title>Intro</title><p>Sentence one.</p>
            <fig id="f1"><label>Figure 1</label><caption><p>Native art.</p></caption><graphic xlink:href="fig1.png"/></fig>
          </sec></body>
        </article>"""
        parser = JatsParser(xml, assets={"fig1.png": base64.b64decode(png_b64)})
        contents = parser.parse()
        texts = [e.text for e in parser.assembler.entries if e.needs_segmentation]
        parser.apply_segmentation(contents, [[t] for t in texts])
        parser.create_content_sections(contents)
        assert contents.figures[0].image_b64 == png_b64

        # Simulate mid-fusion crash after align_jats_to_pdf mutates page_sizes/sentences.
        class _FakeIndex:
            pages = [object()]
            page_sizes = {1: (612.0, 792.0)}
            has_usable_text_layer = False
            front_dois: list[str] = []

        monkeypatch.setattr(fuse_mod, "repaired_font_tables", lambda b: b)
        monkeypatch.setattr(fuse_mod, "build_pdf_fusion_index", lambda b: _FakeIndex())

        def _mutate_then_boom(*_args, **_kwargs):
            contents.page_sizes = {1: (612.0, 792.0)}
            contents.sentences[0].page_number = 1
            raise RuntimeError("simulated mid-fusion crash")

        monkeypatch.setattr(fuse_mod, "align_jats_to_pdf", _mutate_then_boom)
        report = fuse_jats_with_pdf(contents, b"%PDF-1.4\n%%EOF\n")
        assert report.succeeded is False
        assert contents.page_sizes == {}
        assert contents.sentences[0].page_number is None
        assert contents.figures[0].image_b64 == png_b64


@pytest.mark.parametrize(
    ("abstracts", "expected"),
    [
        ('<abstract abstract-type="digest"><p>Other text.</p></abstract>', None),
        (
            '<abstract abstract-type="graphical"><p>Other.</p></abstract>'
            '<trans-abstract xml:lang="fr"><p>Texte.</p></trans-abstract>',
            "Texte.",
        ),
        (
            '<abstract xml:lang="en"><p>English.</p></abstract>'
            '<abstract xml:lang="fr"><p>Français.</p></abstract>',
            "Français.",
        ),
        ("<abstract><p>First.</p></abstract><abstract><p>Second.</p></abstract>", "First."),
    ],
)
def test_one_matching_abstract_or_none(abstracts, expected):
    xml = f"""<article xml:lang="fr">
        <front><article-meta><title-group><article-title>Title</article-title></title-group>
        {abstracts}</article-meta></front>
        <body><sec><title>Abstract</title><p>Body only.</p></sec>
        <sec sec-type="results"><title>Case report</title><p>Result.</p></sec></body>
        </article>""".encode()
    paper = _run_full_export("input.xml", xml)
    assert paper["metadata"]["abstract"] == expected
    assert sum(s["section_type"] == "abstract" for s in paper["section"]) == int(bool(expected))
    assert (
        next(s for s in paper["section"] if s["header"] == "Case report")["section_type"]
        == "results"
    )
    assert score_import_paper(xml, paper)["abstract"]["correct"]


def test_disclosures_and_footnote_targets_are_distinct():
    xml = b"""<article><body><sec sec-type="methods"><title>Plan</title>
        <p>See <xref ref-type="fn" rid="f1">1</xref> and <xref ref-type="fn" rid="f2">2</xref>.</p>
        </sec></body><back><fn-group>
        <fn id="f1" fn-type="COI_statement"><label>1</label><p>No competing interests.</p></fn>
        <fn id="f2"><label>2</label><p>Other note.</p></fn>
        <fn fn-type="financial-disclosure"><p>Funded by A.</p></fn>
        </fn-group><app><title>Details</title><sec><title>Values</title><p>More.</p></sec></app></back></article>"""
    paper = _run_full_export("notes.xml", xml)
    score = score_import_paper(xml, paper)
    assert score["tree"]["disclosure_right"] == score["tree"]["disclosure_asked"] == 2
    assert len(paper["footnote"]) == 1
    assert {x["xref_type"] for x in paper["xref"]} == {"section", "footnote"}
    assert score["counts"]["xref_valid_targets"] == score["counts"]["xref_exact_spans"] == 2
    assert score["tree"]["parent_right"] == score["tree"]["asked"] == 3


def test_declared_disclosures_keep_all_authors_in_metadata():
    xml = b"""<article><body><p>Results.</p></body><back><fn-group>
        <fn fn-type="COI-statement"><p>One author received consulting fees.</p>
        <p>Another author received travel support.</p>
        <p>The other authors declare no competing interests.</p></fn>
        <fn fn-type="other"><p>Editorial correspondence.</p></fn>
        </fn-group></back></article>"""
    paper = _run_full_export("notes.xml", xml)
    assert paper["metadata"]["coi_statement"] == (
        "One author received consulting fees. Another author received travel support. "
        "The other authors declare no competing interests."
    )


def test_subscript_bayes_factors_and_changes_keep_printed_spans():
    xml = """<article><body><p><inline-formula>
        <math xmlns="http://www.w3.org/1998/Math/MathML"><mrow>
        <mi>B</mi><msub><mi>F</mi><mn>10</mn></msub><mo>=</mo><mn>4.2</mn>
        </mrow></math></inline-formula>, BF₀₁ = 0.24,
        ΔF<sub>1,102</sub> = 3.14 and ∆F<sub>2,90</sub> = 4.12.</p></body></article>""".encode()
    paper = _run_full_export("stats.xml", xml)
    assert [(s["lhs"], s["df"], s["verbatim"]) for s in paper["stat"]] == [
        ("BF10", None, "BF₁₀=4.2"),
        ("BF01", None, "BF₀₁ = 0.24"),
        ("ΔF", "1,102", "ΔF₁,₁₀₂ = 3.14"),
        ("∆F", "2,90", "∆F₂,₉₀ = 4.12"),
    ]
    assert score_import_paper(xml, paper)["counts"]["stat_exact_spans"] == 4


def test_non_xml_offsets_still_locate_the_original_spelling():
    from types import SimpleNamespace

    from bibr.export.spans import SpanLocator, equation_span

    text = "BF₁₀ = 4.2 and BF10 = 4.2"
    eq = SimpleNamespace(text_id=1, lhs="BF10", df="", comp="=", rhs="4.2")
    assert equation_span(SpanLocator({1: text}, shared=False), eq) == (
        text.index("BF10"),
        len(text),
    )


def test_split_mathml_powers_decimal_exponents_and_citation_markers():
    xml = """<article><body><p>We used <mml:math><mml:mn>1</mml:mn>
        <mml:msup><mml:mn>0</mml:mn><mml:mrow><mml:mo>−</mml:mo><mml:mn>12</mml:mn></mml:mrow></mml:msup>
        </mml:math>, 10<sup>2.5</sup>, 10<sup>-</sup>²⁰ and 10<sup>3∗</sup>.
        Also 10<sup>-</sup>¹<sup>07</sup> and 10<sup>+</sup>²<sup>0</sup>.
        See 10<sup><xref ref-type="fn" rid="f">1</xref></sup>.</p></body>
        <back><fn-group><fn id="f"><p>A note.</p></fn></fn-group></back></article>""".encode()
    paper = _run_full_export("power.xml", xml)
    body = " ".join(r["text"] for r in paper["text"] if r["kind"] == "body")
    assert "10⁻¹²" in body
    assert "10^2.5" in body
    assert "10⁻²⁰" in body
    assert "10⁻¹⁰⁷" in body
    assert "10⁺²⁰" in body
    assert "10³∗" in body
    assert "10¹" not in body
    assert paper["xref"][0]["contents"] == "1"
    assert score_import_paper(xml, paper)["counts"]["double_raised_text"] == 0


def test_rich_table_already_raised_numbers_are_not_raised_twice():
    xml = RICH_JATS_FIXTURE.replace(b"10<sup>-5</sup>", "10<sup>⁻⁵</sup>".encode())
    table = _run_full_export("unicode.xml", xml)["table"][1]
    assert "10⁻⁵" in table["contents"][1][1]
    assert "10<sup>-5</sup>" in table["html"]


def test_table_rules_do_not_inflate_header_or_body_rows():
    xml = b"""<article><body><table-wrap><table>
        <tr><th colspan="2"><hr/></th></tr>
        <tr><th>Label</th><th>Value</th></tr>
        <tr><td colspan="2"><hr/></td></tr>
        <tr><td>First</td><td>42</td></tr>
        <tr><td>Second</td><td/></tr>
        </table></table-wrap></body></article>"""
    table = _run_full_export("rules.jats", xml)["table"][0]
    assert table["header_rows"] == 1
    assert table["contents"] == [["Label", "Value"], ["First", "42"], ["Second", ""]]


def test_implicit_multirow_header_preserves_frame_and_exports_logical_columns():
    xml = b"""<article><body><table-wrap><table>
        <tr><th rowspan="2">Group</th><th colspan="2">Score</th></tr>
        <tr><th>Before</th><th>After</th></tr>
        <tr><td>First</td><td>12</td><td>24</td></tr>
        </table></table-wrap></body></article>"""
    frame = JatsParser(xml).parse().tables[0].df
    assert list(frame.columns) == ["Group", "Score", "Score"]
    assert frame.values.tolist() == [["Group", "Before", "After"], ["First", "12", "24"]]
    paper = _run_full_export("headers.xml", xml)
    table = paper["table"][0]
    assert table["header_rows"] == 2
    assert table["contents"] == [
        ["Group", "Score / Before", "Score / After"],
        ["First", "12", "24"],
    ]
    assert table["html"].split("</thead>")[0].count("<tr>") == 2
    assert score_import_paper(xml, paper)["archive"]["exact_roundtrip"]


def test_header_rule_is_independent_of_rowspans_in_the_body():
    xml = b"""<article><body><table-wrap><table>
        <tr><th colspan="2"><hr/></th></tr>
        <tr><th>Label</th><th>Value</th></tr>
        <tr><td rowspan="3">First</td><td>12</td></tr>
        <tr><td><hr/></td></tr>
        <tr><td>24</td></tr>
        <tr><td colspan="2"><hr/></td></tr>
        <tr><td>Second</td><td>36</td></tr>
        </table></table-wrap></body></article>"""
    table = _run_full_export("rules.jats", xml)["table"][0]
    assert table["header_rows"] == 1
    assert table["contents"] == [
        ["Label", "Value"],
        ["First", "12"],
        ["First", ""],
        ["First", "24"],
        ["Second", "36"],
    ]


def test_bundle_graphic_requires_exact_filename_or_unique_stem():
    png = _tiny_png_bytes()
    assets = {"figure.png": png, "figure.jpg": b"other"}
    assert resolve_asset_from_map(assets, "figure") is None
    assert resolve_asset_from_map(assets, "figure.tif") is None
    assert resolve_asset_from_map(assets, "dir/Figure.png") == png


def test_prefix_recovery_with_entity_first_and_no_external_resolution(tmp_path):
    target = tmp_path / "secret.txt"
    target.write_text("external text", encoding="utf-8")
    raw = b'<article><body><p>&alpha; <uri xlink:href="https://example.org">site</uri></p></body></article>'
    root = parse_xml(raw)
    assert root[0][0].text == "α "
    assert root[0][0][0].get("{http://www.w3.org/1999/xlink}href") == "https://example.org"
    raw = f'<!DOCTYPE article [<!ENTITY ext SYSTEM "{target.as_uri()}">]><article><body><p>&ext;</p></body></article>'
    assert parse_xml(raw.encode())[0][0].text == "&ext;"


@pytest.mark.parametrize(
    "unsupported",
    [
        b"<book><book-body><book-part><body><book-part><body/></book-part></body></book-part></book-body></book>",
        b"<book-part-wrapper><book-part><other/></book-part></book-part-wrapper>",
        b"<OAI-PMH><GetRecord/><GetRecord/></OAI-PMH>",
        b"<OAI-PMH><GetRecord><record><metadata><article/></metadata><metadata/></record></GetRecord></OAI-PMH>",
        b'<article xmlns="http://www.w3.org/1999/xhtml"><body/></article>',
    ],
)
def test_ambiguous_or_unsupported_xml_has_specific_error(unsupported):
    with pytest.raises(InputValidationError, match="BITS|OAI-PMH|JATS"):
        validate_input_file("ambiguous.xml", unsupported)


def test_archive_rejection_and_companion_selection(tmp_path):
    from bibr.batch.manifest import discover_inputs
    from bibr.input.supported_files import file_stem_of

    xml = b'<article xmlns:h="http://www.w3.org/1999/xhtml"><body><p>Text.</p></body></article>'
    bundle = {"paper.nxml": xml, "paper.pdf": b"%PDF-1.6", "extra.pdf": b"%PDF-1.7"}
    for suffix, pack in (("TAR.GZ", _build_tar_gz), ("TGZ", _build_tar_gz), ("ZIP", _build_zip)):
        path = tmp_path / f"paper.{suffix}"
        data = pack(bundle)
        path.write_bytes(data)
        assert discover_inputs([path]).files == [path]
        assert file_stem_of(path) == "paper"
        result = validate_input_file(path, data)
        assert result.is_valid
        assert result.native_artifact.companion_pdf_bytes == b"%PDF-1.6"
        duplicate = pack({**bundle, "sub/paper.pdf": b"%PDF-1.4"})
        assert validate_input_file(path, duplicate).native_artifact.companion_pdf_bytes is None
        with pytest.raises(InputValidationError, match="single-article"):
            validate_input_file(path, pack({**bundle, "second.jats": xml}))
        for invalid in ("../escape.png", "/abs.png", "inner.zip", "PAPER.nxml"):
            assert validate_input_file(path, pack({**bundle, invalid: b"x"})).is_corrupted
    assert _suffix_for_stdin_payload(_build_zip({"data.txt": b"text"})) == ".zip"
    assert validate_input_file("trailing.tgz", _build_tar_gz(bundle) + b"x").is_corrupted
    assert validate_input_file("truncated.tgz", _build_tar_gz(bundle)[:-6]).is_corrupted
    assert all(p.suffix != ".ZIP" for p in discover_inputs([tmp_path]).files)


@pytest.mark.parametrize(("suffix", "pack"), [(".tgz", _build_tar_gz), (".zip", _build_zip)])
def test_archive_byte_limits_include_skipped_members(monkeypatch, suffix, pack):
    from bibr.input import jats_bundle

    xml = b"<article><body><p>Text.</p></body></article>"
    payload = pack({"paper.xml": xml, "unused.txt": b"x" * 128})
    assert validate_input_file("paper" + suffix, payload).is_valid
    with monkeypatch.context() as limits:
        limits.setattr(jats_bundle, "MAX_ARCHIVE_TOTAL_UNCOMPRESSED", 100)
        assert validate_input_file("paper" + suffix, payload).is_corrupted
    with monkeypatch.context() as limits:
        limits.setattr(jats_bundle, "MAX_XML_BYTES", len(xml) - 1)
        assert validate_input_file("paper" + suffix, payload).is_corrupted
        assert validate_input_file("paper.nxml", xml).is_corrupted

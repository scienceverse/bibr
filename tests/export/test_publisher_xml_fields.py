"""Schema 12.6: what a publisher's XML declares beyond the text.

The tables ``supplement``, ``subject``, ``contributor``, ``review`` and
``review_text`` and the columns ``metadata.article_type``,
``affiliation.ror`` and ``funding.funder_doi`` are the shape metacheck's
publisher-XML reader keeps. Each is omitted when there is nothing to write,
so bibr's own exports are unchanged and a 12.5 export stays a valid 12.6
reader input.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from bibr.export import PaperExport, PaperExportReader
from bibr.export.models import OMITTABLE_ROOT_KEYS
from bibr.export.schema_artifact import schema_file_name

ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "schema_conformance"
SCHEMA_DIR = Path(__file__).resolve().parents[2] / "docs" / "schema"
EXAMPLE = ROOT / "valid" / "from_publisher_xml.json"

NEW_TABLES = ("supplement", "subject", "contributor", "review", "review_text")


def _validator(*, reader: bool):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((SCHEMA_DIR / schema_file_name(reader=reader)).read_text())
    return jsonschema.Draft202012Validator(schema)


def _example() -> dict:
    return json.loads(EXAMPLE.read_text())


def test_new_tables_are_the_only_omittable_root_keys():
    assert set(OMITTABLE_ROOT_KEYS) == set(NEW_TABLES)


def test_bibrs_own_export_writes_none_of_them(export_payload):
    for table in NEW_TABLES:
        assert table not in export_payload, table
    assert "article_type" not in export_payload["metadata"]
    for row in export_payload["affiliation"]:
        assert "ror" not in row
    for row in export_payload["funding"]:
        assert "funder_doi" not in row


def test_the_example_round_trips_through_the_models():
    example = _example()
    dumped = PaperExport.model_validate(example).model_dump(mode="json", by_alias=True)
    for table in NEW_TABLES:
        assert dumped[table] == example[table], table
    assert dumped["metadata"]["article_type"] == "research-article"
    assert dumped["affiliation"][0]["ror"] == "https://ror.org/02c2kyt77"
    assert dumped["funding"][0]["funder_doi"] == "10.13039/501100001659"


def test_a_supplement_caption_is_a_text_row_whose_links_are_in_url():
    example = _example()
    caption_row = example["supplement"][0]["text_id"]
    assert caption_row in {row["text_id"] for row in example["text"]}
    assert any(u["text_id"] == caption_row for u in example["url"])


def test_review_text_stays_out_of_the_paper_text():
    example = _example()
    paper_text = {row["text"] for row in example["text"]}
    assert not paper_text & {row["text"] for row in example["review_text"]}


def test_without_the_new_keys_the_example_is_still_valid():
    example = _example()
    for table in NEW_TABLES:
        example.pop(table)
    example["metadata"].pop("article_type")
    example["affiliation"][0].pop("ror")
    example["funding"][0].pop("funder_doi")
    assert not list(_validator(reader=False).iter_errors(example))
    PaperExport.model_validate(example)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("review", 0, "review_type"), "blog_post"),
        (("review", 0, "date"), "January 2026"),
        (("supplement", 0, "doi"), "10.1234/JTC.2026.001.S001"),
        (("contributor", 1, "orcid"), "0000-0002-1825-0097"),
        (("affiliation", 0, "ror"), "02c2kyt77"),
        (("funding", 0, "funder_doi"), "https://doi.org/10.13039/501100001659"),
        (("subject", 0, "term"), ""),
    ],
    ids=lambda v: ".".join(map(str, v)) if isinstance(v, tuple) else None,
)
def test_strict_schema_rejects_values_off_their_format(path, value):
    example = _example()
    node = example
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    assert list(_validator(reader=False).iter_errors(example))
    with pytest.raises(ValidationError):
        PaperExport.model_validate(example)


def test_reader_accepts_a_review_type_a_later_minor_adds():
    example = _example()
    example["review"][0]["review_type"] = "community_review"
    assert not list(_validator(reader=True).iter_errors(example))
    PaperExportReader.model_validate(example)


def test_reader_accepts_a_12_5_export_without_the_new_keys():
    example = _example()
    example["schema_version"] = "12.5"
    for table in NEW_TABLES:
        example.pop(table)
    example["metadata"].pop("article_type")
    example["affiliation"][0].pop("ror")
    example["funding"][0].pop("funder_doi")
    assert not list(_validator(reader=True).iter_errors(example))
    PaperExportReader.model_validate(example)


def test_result_exposes_12_6_tables_and_optional_metadata_fields():
    from bibr.api import Records, Result

    example = _example()
    res = Result(example)
    assert isinstance(res.supplement, Records) and len(res.supplements) == len(
        example["supplement"]
    )
    assert isinstance(res.subject, Records) and len(res.subjects) == len(example["subject"])
    assert isinstance(res.contributor, Records) and len(res.contributors) == len(
        example["contributor"]
    )
    assert isinstance(res.review, Records) and len(res.reviews) == len(example["review"])
    assert isinstance(res.review_text, Records) and len(res.review_text) == len(
        example["review_text"]
    )
    assert res.article_type == "research-article"

    # When omitted (e.g. a PDF or 12.5 export), missing tables resolve as empty
    # Records and omitted optional metadata fields resolve as None.
    stripped = _example()
    for table in NEW_TABLES:
        stripped.pop(table)
    stripped["metadata"].pop("article_type", None)
    stripped["metadata"].pop("title_formatted", None)
    stripped["metadata"].pop("abstract_formatted", None)
    res_empty = Result(stripped)
    for table in NEW_TABLES:
        val = getattr(res_empty, table)
        assert isinstance(val, Records) and len(val) == 0
    assert res_empty.article_type is None
    assert res_empty.title_formatted is None
    assert res_empty.abstract_formatted is None


def test_write_tables_exports_all_five_12_6_tables(tmp_path):
    import pyarrow.parquet as pq

    from bibr.export.tables import write_tables

    example = _example()
    report = write_tables([example], tmp_path)
    for table in NEW_TABLES:
        assert table in report.files
        rows = pq.read_table(tmp_path / f"{table}.parquet").to_pylist()
        assert len(rows) == len(example[table])


def test_validate_export_checks_12_6_keys_fks_and_inline_formatting():
    import copy

    from bibr.export.validation import validate_export

    clean = _example()
    codes_clean = {i.code for i in validate_export(clean)}
    assert "VAL_DANGLING_REF" not in codes_clean
    assert "VAL_DUPLICATE_PK" not in codes_clean
    assert "VAL_INLINE_FORMATTING" not in codes_clean

    # Duplicate PK in a 12.6 table
    dup = copy.deepcopy(clean)
    dup["subject"].append(dict(dup["subject"][0]))
    assert "VAL_DUPLICATE_PK" in {i.code for i in validate_export(dup)}

    # Dangling FK from review_text.review_id and review.contributor_ids
    bad_rt = copy.deepcopy(clean)
    bad_rt["review_text"][0]["review_id"] = 999
    assert "VAL_DANGLING_REF" in {i.code for i in validate_export(bad_rt)}

    bad_rev = copy.deepcopy(clean)
    bad_rev["review"][0]["contributor_ids"] = [999]
    assert "VAL_DANGLING_REF" in {i.code for i in validate_export(bad_rev)}

    bad_supp = copy.deepcopy(clean)
    bad_supp["supplement"][0]["text_id"] = 99999
    assert "VAL_DANGLING_REF" in {i.code for i in validate_export(bad_supp)}

    # Inline formatting invariant check (rejects disallowed tag or plain mismatch;
    # ignores display equations with text == "[equation]")
    bad_fmt = copy.deepcopy(clean)
    bad_fmt["text"][0]["formatted"] = '<span class="x">' + bad_fmt["text"][0]["text"] + "</span>"
    assert "VAL_INLINE_FORMATTING" in {i.code for i in validate_export(bad_fmt)}

    bad_mismatch = copy.deepcopy(clean)
    bad_mismatch["metadata"]["title_formatted"] = "<i>Different title</i>"
    assert "VAL_INLINE_FORMATTING" in {i.code for i in validate_export(bad_mismatch)}

    eq_ok = copy.deepcopy(clean)
    eq_ok["text"][0]["text"] = "[equation]"
    eq_ok["text"][0]["formatted"] = r"\alpha < \beta"
    assert "VAL_INLINE_FORMATTING" not in {i.code for i in validate_export(eq_ok)}


def test_mcp_text_row_keeps_formatted_when_present():
    pytest.importorskip("mcp")
    from bibr.mcp_server import _text_row

    plain_row = {"text_id": 1, "text": "Hi", "section_id": 1, "paragraph_id": 1, "page_number": 1}
    assert "formatted" not in _text_row(plain_row)
    styled_row = {**plain_row, "formatted": "<i>Hi</i>"}
    assert _text_row(styled_row)["formatted"] == "<i>Hi</i>"


def test_jats_native_populates_all_schema_12_6_publisher_xml_fields(tmp_path):
    """End-to-end JATS XML → Paper → export_paper_to_json populates every
    12.6 publisher-XML field and validates cleanly against strict 12.6 schema."""
    from bibr.export.json_export import export_paper_to_json
    from bibr.export.validation import validate_export
    from bibr.input.file import InputFile, InputFormat
    from bibr.input.jats_native import JatsParser
    from bibr.paper import Paper

    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink" xml:lang="en" article-type="research-article">
  <front>
    <article-meta>
      <article-categories>
        <subj-group subj-group-type="heading"><subject>Research Article</subject></subj-group>
        <subj-group subj-group-type="discipline"><subject>Biochemistry</subject></subj-group>
      </article-categories>
      <title-group><article-title>Publisher <i>XML</i> Study</article-title></title-group>
      <contrib-group>
        <contrib contrib-type="author" corresp="yes">
          <name><surname>Smith</surname><given-names>Anna B.</given-names></name>
          <xref ref-type="aff" rid="aff1"/>
        </contrib>
        <contrib contrib-type="editor">
          <name><surname>Editor</surname><given-names>Edith</given-names></name>
          <role>Academic Editor</role>
        </contrib>
      </contrib-group>
      <aff id="aff1">
        <institution-wrap>
          <institution>Eindhoven University of Technology</institution>
          <institution-id institution-id-type="ror">https://ror.org/02c2kyt77</institution-id>
        </institution-wrap>, Eindhoven, The Netherlands
      </aff>
      <kwd-group><kwd>open science</kwd></kwd-group>
      <kwd-group kwd-group-type="open-science-badge">
        <kwd code="open-data">Open Data</kwd>
      </kwd-group>
      <funding-group>
        <award-group>
          <funding-source>
            <institution-wrap>
              <institution>Test Foundation</institution>
              <institution-id institution-id-type="FundRef">10.13039/501100001659</institution-id>
            </institution-wrap>
          </funding-source>
          <award-id>TF-123</award-id>
        </award-group>
        <funding-statement>Funded by Test Foundation (TF-123).</funding-statement>
      </funding-group>
    </article-meta>
  </front>
  <body>
    <sec><title>Introduction</title><p>All data are on OSF.</p></sec>
    <supplementary-material xlink:href="https://example.org/s1_data.csv" mimetype="text" mime-subtype="csv">
      <object-id pub-id-type="doi">10.1234/JTC.2026.001.S001</object-id>
      <label>Data S1</label>
      <caption><p>Raw data, also at <ext-link xlink:href="https://osf.io/abcde">https://osf.io/abcde</ext-link>.</p></caption>
    </supplementary-material>
  </body>
  <sub-article article-type="referee-report" id="sa1">
    <front-stub>
      <article-id pub-id-type="doi">10.1234/JTC.2026.001.R001</article-id>
      <title-group><article-title>Referee report 1</article-title></title-group>
      <contrib-group>
        <contrib contrib-type="reviewer">
          <name><surname>Reviewer</surname><given-names>Rita</given-names></name>
          <contrib-id contrib-id-type="orcid">0000-0002-1825-0097</contrib-id>
          <aff>Utrecht University</aff>
        </contrib>
      </contrib-group>
      <pub-date><year>2026</year><month>1</month></pub-date>
    </front-stub>
    <body><p>The reviewer liked it.</p></body>
  </sub-article>
  <sub-article article-type="reply" id="sa2">
    <front-stub>
      <title-group><article-title>Author response</article-title></title-group>
      <pub-date><year>2026</year><month>2</month><day>2</day></pub-date>
    </front-stub>
    <body><p>We thank the reviewer.</p></body>
  </sub-article>
</article>
"""
    parser = JatsParser(xml)
    contents = parser.parse()
    segments = [[e.text] for e in parser.assembler.entries]
    parser.apply_segmentation(contents, segments)
    parser.create_content_sections(contents)

    f = tmp_path / "pub.xml"
    f.write_bytes(xml)
    paper = Paper(
        input_file=InputFile(
            path=f,
            file_hash="a" * 16,
            sha256="a" * 64,
            input_format=InputFormat(
                file_extension=".xml", detected_mime_type="application/xml", file_type="xml"
            ),
        ),
        contents=contents,
        metadata=contents.preparsed_metadata,
    )
    payload = export_paper_to_json(paper)

    # Strict schema + model + export validator checks
    assert not list(_validator(reader=False).iter_errors(payload))
    PaperExport.model_validate(payload)
    val_codes = {i.code for i in validate_export(payload)}
    assert "VAL_DANGLING_REF" not in val_codes
    assert "VAL_DUPLICATE_PK" not in val_codes
    assert "VAL_INLINE_FORMATTING" not in val_codes

    # Verify every 12.6 field
    assert payload["metadata"]["article_type"] == "research-article"
    assert payload["metadata"]["keywords"] == ["open science"]
    assert payload["affiliation"][0]["ror"] == "https://ror.org/02c2kyt77"
    assert payload["funding"] == [
        {
            "funding_id": 1,
            "funder": "Test Foundation",
            "award_ids": ["TF-123"],
            "funder_doi": "10.13039/501100001659",
        }
    ]
    assert len(payload["supplement"]) == 1
    supp = payload["supplement"][0]
    assert supp["label"] == "Data S1"
    assert supp["doi"] == "10.1234/jtc.2026.001.s001"
    assert supp["url"] == "https://example.org/s1_data.csv"
    assert supp["file_name"] == "s1_data.csv"
    assert supp["media_type"] == "text/csv"
    assert supp["text_id"] in {r["text_id"] for r in payload["text"]}
    assert any(
        u["text_id"] == supp["text_id"] and u["href"] == "https://osf.io/abcde"
        for u in payload["url"]
    )

    assert [(s["scheme"], s["term"], s["code"]) for s in payload["subject"]] == [
        ("heading", "Research Article", None),
        ("discipline", "Biochemistry", None),
        ("open-science-badge", "Open Data", "open-data"),
    ]
    assert len(payload["contributor"]) == 2
    assert payload["contributor"][0]["family"] == "Editor"
    assert payload["contributor"][0]["role"] == ["Academic Editor"]
    assert payload["contributor"][1]["orcid"] == "https://orcid.org/0000-0002-1825-0097"
    assert payload["contributor"][1]["affiliation"] == "Utrecht University"

    assert len(payload["review"]) == 2
    assert payload["review"][0]["review_type"] == "referee_report"
    assert payload["review"][0]["date"] == "2026-01"
    assert payload["review"][0]["doi"] == "10.1234/jtc.2026.001.r001"
    assert payload["review"][0]["contributor_ids"] == [2]
    assert payload["review"][1]["review_type"] == "author_response"
    assert payload["review"][1]["date"] == "2026-02-02"

    # Peer-review text stays strictly out of text[]
    paper_texts = {r["text"] for r in payload["text"]}
    review_texts = {r["text"] for r in payload["review_text"]}
    assert review_texts == {"The reviewer liked it.", "We thank the reviewer."}
    assert not (paper_texts & review_texts)

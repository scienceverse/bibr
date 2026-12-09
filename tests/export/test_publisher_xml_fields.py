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

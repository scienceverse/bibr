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

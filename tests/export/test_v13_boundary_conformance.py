"""Canonical Schema v13 producer bundle and boundary conformance tests.

Exercises the producer-published JSON Schema v13 bundle
(``docs/schema/bibr-export-v13{,-reader,-core}.schema.json``) and every
mandatory cross-repo boundary case documented in Audit Section 7 Phase 1.1:

1. ``url.where == "furniture"`` with ``text_id=None, table_id=None``
2. ``text.kind == "reference"`` with ``section_id=None``
3. Valid ``StatExport`` with ``start=None, end=None`` (null offsets),
   Unicode minus (``−``, U+2212), and comparators (``≤``, ``≥``, ``<``, ``>``, ``=``)
4. Table with populated ``table.html`` and empty ``contents=[]``
5. Multi-level continued table (``header_rows=2``, 2 ``<table>`` pieces in
   ``html``, flattened ``contents``)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, get_args

import pytest

from bibr.export import CorePaperExport, PaperExport, PaperExportReader
from bibr.export.models import MetadataExport, StatCompLiteral, TextKindLiteral, UrlWhereLiteral
from bibr.export.schema_artifact import build_export_schema, schema_file_name

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = REPO_ROOT / "docs" / "schema"
BOUNDARY_FIXTURE = (
    REPO_ROOT / "tests" / "fixtures" / "schema_conformance" / "valid" / "v13_boundary_cases.json"
)
UNICODE_MINUS = "\u2212"


def _load_fixture() -> dict[str, Any]:
    data = json.loads(BOUNDARY_FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _load_schema(*, reader: bool = False, core: bool = False) -> dict[str, Any]:
    path = SCHEMA_DIR / schema_file_name(reader=reader, core=core)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


@pytest.mark.parametrize(
    ("reader", "core"),
    [(False, False), (True, False), (False, True)],
    ids=["strict", "reader", "core"],
)
def test_published_v13_schema_bundle_matches_models_and_exposes_boundary_fields(
    reader: bool, core: bool
) -> None:
    on_disk = _load_schema(reader=reader, core=core)
    assert on_disk == build_export_schema(reader=reader, core=core)

    suffix = "Reader" if reader else ""
    defs = on_disk["$defs"]

    # UrlExport.where carries "furniture" and nullable text_id / table_id
    url_props = defs[f"UrlExport{suffix}"]["properties"]
    assert "where" in url_props
    assert url_props["text_id"]["type"] == ["integer", "null"]
    assert url_props["table_id"]["type"] == ["integer", "null"]
    if reader:
        assert set(url_props["where"]["examples"]) == set(get_args(UrlWhereLiteral))
    else:
        assert "furniture" in url_props["where"]["enum"]
        assert None in url_props["where"]["enum"]

    # TableExport.html, contents, header_rows
    table_props = defs[f"TableExport{suffix}"]["properties"]
    assert table_props["html"]["type"] == ["string", "null"]
    assert table_props["contents"]["type"] == "array"
    assert "minItems" not in table_props["contents"]
    assert table_props["header_rows"]["type"] == ["integer", "null"]
    assert table_props["header_rows"]["minimum"] == 0

    # StatExport nullable start/end and comparator vocabulary
    stat_props = defs[f"StatExport{suffix}"]["properties"]
    assert stat_props["start"]["type"] == ["integer", "null"]
    assert stat_props["end"]["type"] == ["integer", "null"]
    expected_comps = set(get_args(StatCompLiteral))
    if reader:
        assert set(stat_props["comp"]["examples"]) == expected_comps
    else:
        assert set(stat_props["comp"]["enum"]) == expected_comps
    for required_comp in ("≤", "≥", "<", ">", "="):
        assert required_comp in expected_comps

    # TextExport.kind includes "reference" and nullable section_id
    text_props = defs[f"TextExport{suffix}"]["properties"]
    assert text_props["section_id"]["type"] == ["integer", "null"]
    if reader:
        assert set(text_props["kind"]["examples"]) == set(get_args(TextKindLiteral))
    else:
        assert set(text_props["kind"]["enum"]) == set(get_args(TextKindLiteral))

    # MetadataExport declares every field from MetadataExport model
    meta_props = defs[f"MetadataExport{suffix}"]["properties"]
    assert set(meta_props) == set(MetadataExport.model_fields)


def test_boundary_fixture_validates_against_pydantic_models_and_all_v13_json_schemas() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    payload = _load_fixture()

    # Exact root key order matching PaperExport producer contract.
    assert list(payload) == list(PaperExport.model_fields)

    # Pydantic validation across strict producer, lenient reader, and CC0 core models.
    strict_model = PaperExport.model_validate(payload)
    reader_model = PaperExportReader.model_validate(payload)
    core_model = CorePaperExport.model_validate(payload)
    assert strict_model.schema_version == "13.0"
    assert reader_model.schema_version == "13.0"
    assert core_model.schema_version == "13.0"

    # Draft 2020-12 JSON Schema validation against all three published artifacts.
    for label, kwargs in (
        ("strict", {}),
        ("reader", {"reader": True}),
        ("core", {"core": True}),
    ):
        validator = jsonschema.Draft202012Validator(_load_schema(**kwargs))
        errors = list(validator.iter_errors(payload))
        assert not errors, f"{label} schema rejected v13 boundary fixture: {errors}"


def test_boundary_case_furniture_url_and_all_url_locations() -> None:
    model = PaperExport.model_validate(_load_fixture())

    furniture_urls = [u for u in model.url if u.where == "furniture"]
    assert len(furniture_urls) == 1
    furn = furniture_urls[0]
    assert furn.text_id is None
    assert furn.table_id is None
    assert furn.start is None
    assert furn.end is None

    # All four UrlWhereLiteral values appear and span-located URLs slice cleanly.
    assert {u.where for u in model.url} == {"furniture", "body", "table", "references"}
    text_by_id = {row.text_id: row.text for row in model.text}
    for u in model.url:
        if u.start is not None and u.end is not None:
            assert u.text_id is not None
            assert text_by_id[u.text_id][u.start : u.end] == (u.link_text or u.href)
    for x in model.xref:
        if x.start is not None and x.end is not None:
            assert text_by_id[x.text_id][x.start : x.end] == x.contents


def test_boundary_case_reference_text_without_section_id() -> None:
    model = PaperExport.model_validate(_load_fixture())

    unsectioned_refs = [t for t in model.text if t.kind == "reference" and t.section_id is None]
    assert len(unsectioned_refs) == 1
    ref_row = unsectioned_refs[0]
    assert "Keller, M. (2024)" in ref_row.text
    assert any(b.text_id == ref_row.text_id for b in model.bib)
    assert any(b.text_id is None for b in model.bib)

    # All five v13 text kinds are represented.
    assert {t.kind for t in model.text} == {"abstract", "body", "reference", "caption", "footnote"}


def test_boundary_case_stat_null_offsets_unicode_minus_and_comparators() -> None:
    model = PaperExport.model_validate(_load_fixture())

    null_offset_stats = [s for s in model.stat if s.start is None and s.end is None]
    assert len(null_offset_stats) >= 5
    assert all(s.verbatim is None for s in null_offset_stats)

    # Unicode minus (U+2212) present in null-offset AND span-located StatExport rows.
    unicode_minus_stats = [s for s in model.stat if UNICODE_MINUS in s.rhs]
    assert any(s.start is None and s.end is None for s in unicode_minus_stats)
    located_minus = [s for s in unicode_minus_stats if s.start is not None and s.end is not None]
    assert len(located_minus) == 1
    text_by_id = {row.text_id: row.text for row in model.text}
    loc = located_minus[0]
    assert loc.start is not None and loc.end is not None
    assert text_by_id[loc.text_id][loc.start : loc.end] == loc.verbatim
    assert loc.verbatim is not None and UNICODE_MINUS in loc.verbatim

    # Mandatory comparator coverage: <=, >=, <, >, =
    comps = {s.comp for s in model.stat}
    assert {"≤", "≥", "<", ">", "="} <= comps


def test_boundary_case_html_populated_with_empty_contents_table() -> None:
    model = PaperExport.model_validate(_load_fixture())

    html_only_tables = [t for t in model.table if t.html and t.contents == []]
    assert len(html_only_tables) == 1
    tbl = html_only_tables[0]
    assert tbl.html is not None and "<table" in tbl.html
    assert tbl.contents == []
    assert tbl.header_rows == 1


def test_boundary_case_multilevel_continued_table() -> None:
    model = PaperExport.model_validate(_load_fixture())

    continued_tables = [
        t for t in model.table if t.header_rows == 2 and t.html is not None and t.contents
    ]
    assert len(continued_tables) == 1
    tbl = continued_tables[0]
    assert tbl.html is not None

    pieces = len(re.findall(r"<table\b", tbl.html))
    html_rows = len(re.findall(r"<tr\b", tbl.html))
    assert pieces == 2
    assert tbl.header_rows == 2
    # Flattened header in contents[0] plus all merged data rows from both pieces.
    assert len(tbl.contents) == 5
    assert any(" / " in col for col in tbl.contents[0])
    assert html_rows - len(tbl.contents) == pieces * tbl.header_rows - 1
    # Unicode minus and comparators preserved in continued table cells.
    flat_cells = [cell for row in tbl.contents[1:] for cell in row]
    assert any(UNICODE_MINUS in cell for cell in flat_cells)
    assert any(cell.startswith("<") for cell in flat_cells)
    assert any(cell.startswith("≤") for cell in flat_cells)
    assert any(cell.startswith(">") for cell in flat_cells)

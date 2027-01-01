"""The XML answer key must detect bad exports even if their fields agree."""

from __future__ import annotations

import pytest

from evaluation.jats_import_metrics import score_import_paper
from evaluation.jats_metrics import parse_oracle_xml, xml_inputs

SOURCE = b"""<article xml:lang="fr"><front><article-meta>
    <abstract abstract-type="author-summary"><p>Wrong part</p></abstract>
    <abstract xml:lang="en"><p>Other language</p></abstract>
    <abstract xml:lang="fr"><title>Abstract</title>
       <sec><title>Results</title><p>One result.</p></sec>
       <fig><caption><p>Separate caption</p></caption></fig>
    </abstract>
    <permissions><license><ali:license_ref>https://example.org/license</ali:license_ref></license></permissions>
</article-meta></front>
<body>
    <sec><title>Parent</title><sec sec-type="methods"><title>Detail</title>
        <p>n = 10<sup>6</sup>, 210<sup>4</sup>, 10<sup><xref>5</xref></sup>.</p></sec></sec>
    <sec><title>Parent</title><sec><title>Detail</title><p>Other detail</p></sec></sec>
    <table-wrap><table><tr><th>Values</th></tr><tr><td>10<sup>-4</sup></td></tr></table></table-wrap>
</body><back><notes notes-type="coi-statement"><p>None.</p></notes></back></article>"""


def prediction():
    return {
        "metadata": {
            "abstract": "Results: One result.",
            "license_url": "https://example.org/license",
        },
        "section": [
            {"section_id": 1, "section_type": "abstract", "header": "Abstract", "level": 1},
            {"section_id": 2, "section_type": "intro", "header": "Parent", "level": 1},
            {
                "section_id": 3,
                "section_type": "method",
                "header": "Detail",
                "level": 2,
                "parent_section_id": 2,
            },
            {"section_id": 4, "section_type": "intro", "header": "Parent", "level": 1},
            {
                "section_id": 5,
                "section_type": "results",
                "header": "Detail",
                "level": 2,
                "parent_section_id": 4,
            },
            {"section_id": 6, "section_type": "coi", "level": 1},
        ],
        "text": [
            {"text_id": 1, "section_id": 1, "kind": "abstract", "text": "Results: One result."},
            {"text_id": 2, "section_id": 3, "kind": "body", "text": "n = 10⁶"},
            {"text_id": 3, "section_id": 6, "kind": "body", "text": "None."},
        ],
        "table": [
            {"contents": [["Values"], ["10⁻⁴"]], "html": "<table><tr><td>10-4</td></tr></table>"}
        ],
    }


def score(export):
    return score_import_paper(SOURCE, export, check_archive=False)


@pytest.mark.parametrize("wrong", ["", "Wrong part", "Other language"])
def test_empty_or_wrong_abstract_is_a_miss_even_if_fields_agree(wrong):
    export = prediction()
    assert score(export)["abstract"]["correct"]
    export["metadata"]["abstract"] = wrong
    export["text"][0]["text"] = wrong
    assert not score(export)["abstract"]["correct"]


def test_duplicate_abstract_or_wrong_owner_is_a_miss():
    export = prediction()
    export["section"].append({**export["section"][0], "section_id": 7})
    assert not score(export)["abstract"]["correct"]
    export["section"].pop()
    export["text"][0]["section_id"] = 2
    assert not score(export)["abstract"]["correct"]


def test_parent_by_occurrence_type_and_disclosure():
    export = prediction()
    before = score(export)["tree"]
    assert before["parent_right"] == before["level_right"] == before["asked"] == 4
    assert before["disclosure_right"] == before["declared_type_right"] == 1
    export["section"][4].update(parent_section_id=2, level=1)
    export["section"][2]["section_type"] = "results"
    export["section"][5]["section_type"] = "intro"
    after = score(export)["tree"]
    assert after["parent_right"] == after["level_right"] == 3
    assert after["disclosure_right"] == after["declared_type_right"] == 0


def test_power_and_licence_checks_use_the_xml():
    export = prediction()
    result = score(export)
    assert result["counts"]["license_asked"] == result["counts"]["license_right"] == 1
    assert result["powers"]["unsigned_text_asked"] == result["powers"]["unsigned_text_right"] == 1
    assert result["powers"]["signed_contents_right"] == result["powers"]["signed_html_asked"] == 1
    assert result["powers"]["signed_html_right"] == 0
    export["metadata"]["license_url"] = "https://example.org/wrong"
    export["text"][1]["text"] = "n = 106"
    assert score(export)["powers"]["unsigned_text_right"] == 0
    assert score(export)["counts"]["license_right"] == 0


def test_manifest_looks_up_only_named_paths(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("paper")
    source = tmp_path / "paper.nxml"
    source.write_bytes(SOURCE)
    monkeypatch.setattr(type(tmp_path), "glob", lambda *_: pytest.fail("unexpected enumeration"))
    assert xml_inputs(tmp_path, manifest, flat=True) == {"paper": source}


def test_xml_key_does_not_call_the_native_parser(monkeypatch):
    from bibr.input import xml_entities

    monkeypatch.setattr(xml_entities, "parse_xml", lambda *_: pytest.fail("used importer"))
    root = parse_oracle_xml(
        b'<article><ext-link xlink:href="https://example.org/">&alpha;</ext-link></article>'
    )
    assert root[0].text == "α"
    assert root[0].get("{http://www.w3.org/1999/xlink}href") == "https://example.org/"

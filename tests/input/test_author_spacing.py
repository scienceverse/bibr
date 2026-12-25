"""PDF doc-info may corroborate word boundaries in numbered bylines."""

import pytest

from bibr.input.pdf_metadata import (
    harvest_docinfo,
    pdf_creator_names,
    read_docinfo,
    restore_author_spaces,
)
from bibr.paper import doc_info_candidates


@pytest.mark.parametrize("separator", ["; ", ", "])
def test_restore_glued_names_and_keep_printed_order_and_linebreaks(separator):
    authors = ["Kai Lee", "Nadia Rivera", "One Missing", "Elisa Mae Gold-Berg"]
    text = "Elisa\r\nMaeGold-Berg 1, NadiaRivera2,3, Kai Lee 3"
    info = harvest_docinfo({"Author": separator.join(authors)}, text)
    assert doc_info_candidates(info) == {}
    assert restore_author_spaces(text, info["_author_spaces"]) == (
        "Elisa\r\nMae Gold-Berg 1, Nadia Rivera2,3, Kai Lee 3"
    )
    assert restore_author_spaces("NadiaRivera, DrNadiaRivera1", info["_author_spaces"]) == (
        "NadiaRivera, DrNadiaRivera1"
    )


@pytest.mark.parametrize(
    ("info", "text"),
    [
        ("Nadia Rivera", "NadiaRivera1"),
        ("Nadia Rivera; Kai Lee; Nora West", "NadiaRivera1, Kai Lee2, Noor West3"),
        ("Nadia Rivera; Kai Lee; Nora West", "NadiaRivera, Kai Lee, Nora West"),
        ("Nadia Rivera; Nadi ARivera; Kai Lee; Nora West", "NadiaRivera1, Kai Lee2, Nora West3"),
        ("Nadia Rivera; Kai Lee; Nora West", "Nadia Rivera1, Kai Lee2, Nora West3"),
        ("Nad iarivera; Kai Lee; Nora West", "Nadiarivera1, Kai Lee2, Nora West3"),
    ],
)
def test_ignore_junk_unverified_or_already_spaced_authors(info, text):
    assert harvest_docinfo({"Author": info}, text) == {}


def test_a_broken_author_field_does_not_cost_other_fields():
    class Doc:
        def get_metadata_value(self, key):
            return {"Title": "A study of tides", "Subject": "", "Keywords": "rain"}[key]

    assert read_docinfo(Doc())["Title"] == "A study of tides"


_CREATORS = (
    b"<dc:creator><rdf:Seq><rdf:li>Nadia Rivera</rdf:li>"
    b"<rdf:li>Jos&#233; Liu</rdf:li></rdf:Seq></dc:creator>"
)


def test_one_creator_sequence_agrees_with_the_document_author_and_the_page():
    assert pdf_creator_names(_CREATORS, {"Author": "Nadia Rivera"}, "N. Rivera, J. Liu") == (
        "Nadia Rivera",
        "José Liu",
    )


def test_creator_list_uses_the_same_spacing_proof_as_the_document_info_author_list():
    packet = _CREATORS.replace(b"</rdf:Seq>", b"<rdf:li>Kai Lee</rdf:li></rdf:Seq>")
    info = {"Author": "Nadia Rivera"}
    text = "Nadia Rivera1, José Liu2, KaiLee2"
    hints = harvest_docinfo(info, text, pdf_bytes=packet)
    assert hints["_author_spaces"] == ["Kai Lee"]
    assert doc_info_candidates(hints) == {}
    missing = text.replace("José Liu", "Someone Else")
    assert "_author_spaces" not in harvest_docinfo(info, missing, pdf_bytes=packet)


@pytest.mark.parametrize(
    ("packet", "first", "page"),
    [
        (_CREATORS, "Nadia Rivera", "Other names"),
        (_CREATORS, "Admin", "N. Rivera"),
        (_CREATORS + _CREATORS, "Nadia Rivera", "N. Rivera"),
        (_CREATORS[:-4], "Nadia Rivera", "N. Rivera"),
        (_CREATORS.replace(b"Jos", b"\xff"), "Nadia Rivera", "N. Rivera"),
        (_CREATORS.replace(b"Jos", b"<foo>Jos</foo>"), "Nadia Rivera", "N. Rivera"),
    ],
)
def test_unverified_or_malformed_creator_packets_are_ignored(packet, first, page):
    assert not pdf_creator_names(packet, {"Author": first}, page)

from __future__ import annotations

from bibr.extract.front_role_features import FrontRegion
from bibr.front_tagger.contract import (
    BIO_TAGS,
    CONTRACT_VERSION,
    FEATURE_DIM,
    FEATURE_KEYS,
    SYMBOL_MARKS,
    WORD_RE,
    build_tagger_input,
)

from .helpers import regions, tagger_input


def test_marks_glued_to_names_split_off():
    assert WORD_RE.findall("Smith1,2, O'Neil* and Jean-Pierre") == [
        "Smith",
        "1",
        ",",
        "2",
        ",",
        "O'Neil",
        "*",
        "and",
        "Jean-Pierre",
    ]


def test_cjk_characters_are_words_of_their_own():
    assert WORD_RE.findall("张伟，李娜") == ["张", "伟", "，", "李", "娜"]
    assert WORD_RE.findall("Müller über") == ["Müller", "über"]


def test_regions_join_with_newlines_and_offsets_index_the_text():
    inp = tagger_input(("doc_title", "A study\nof things"), ("text", "Ann Lee1"))
    assert inp.text == "A study of things\nAnn Lee1"
    assert [inp.text[w.start : w.end] for w in inp.words] == [w.text for w in inp.words]
    assert [w.region for w in inp.words] == [0, 0, 0, 0, 1, 1, 1]
    assert all(len(row) == FEATURE_DIM == len(FEATURE_KEYS) for row in inp.features)


def test_a_non_breaking_hyphen_is_read_as_the_plain_one():
    printed = "Ann Lee\u2011Moss1,\nBo Vik\u2010Dal2 \u2013 Eva Ost"
    inp = tagger_input(("doc_title", "Long\u2011term tides"), ("text", printed))
    # Only that hyphen, one character for one; the region keeps its print.
    assert inp.text == "Long-term tides\nAnn Lee-Moss1, Bo Vik\u2010Dal2 \u2013 Eva Ost"
    assert [inp.text[w.start : w.end] for w in inp.words] == [w.text for w in inp.words]
    assert [w.text for w in inp.words][2:4] == ["Ann", "Lee-Moss"]
    assert [w.text for w in inp.words][7:10] == ["Vik", "\u2010", "Dal"]
    assert inp.regions[1].text == printed


def test_non_text_regions_and_later_pages_are_left_out():
    rows = [
        *regions(("image", "Figure text"), ("doc_title", "Title")),
        FrontRegion(page=2, index=0, label="text", text="Body", x0=0, y0=0, x1=1, y1=0.1),
    ]
    inp = build_tagger_input(rows)
    assert inp.text == "Title"


def test_layout_label_is_one_hot():
    inp = tagger_input(("header", "Running head"), ("weird_label", "x"))
    header_col = FEATURE_KEYS.index("label_header")
    other_col = FEATURE_KEYS.index("label_other")
    assert inp.features[0][header_col] == 1.0
    assert inp.features[-1][other_col] == 1.0 and inp.features[-1][header_col] == 0.0


def test_tag_set_is_bio_over_fields():
    assert BIO_TAGS[0] == "O"
    assert "B-FURNITURE" in BIO_TAGS and "I-AFF_MARK" in BIO_TAGS
    assert len(BIO_TAGS) % 2 == 1


def test_contract_version_remains_2():
    # Bumping CONTRACT_VERSION would break compatibility with the shipped ONNX bundle.
    assert CONTRACT_VERSION == 2


def test_envelope_marks_have_is_mark_feature():
    is_mark_col = FEATURE_KEYS.index("is_mark")
    assert "✉" in SYMBOL_MARKS

    plain = tagger_input(("text", "Jane Doe✉"))
    assert [w.text for w in plain.words] == ["Jane", "Doe", "✉"]
    assert plain.features[0][is_mark_col] == 0.0
    assert plain.features[2][is_mark_col] == 1.0

    emoji = tagger_input(("text", "Jane Doe✉️"))
    envelope_indices = [i for i, w in enumerate(emoji.words) if w.text == "✉"]
    assert len(envelope_indices) == 1
    assert emoji.features[envelope_indices[0]][is_mark_col] == 1.0

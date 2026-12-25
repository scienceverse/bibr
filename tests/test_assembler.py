"""Contract tests for the shared :class:`DocumentAssembler`.

These lock the invariants the PDF/DOCX parsers rely on after the deferred-text
machinery was extracted: typed entries with inline side-channels (replacing the
old parallel arrays + padding logic), segmentable counting/validation, and the
emission loop's text_id / paragraph_id / last_text_id bookkeeping.
"""

from __future__ import annotations

import re

import pytest

from bibr.paper_contents import PaperSentence, Provenance
from bibr.structure.assembler import DeferredText, DocumentAssembler


def _factory(entry: DeferredText, text: str, text_id: int, paragraph_id: int) -> PaperSentence:
    """Minimal factory that carries the entry side-channels onto the sentence."""
    return PaperSentence(
        text_id=text_id,
        text=text,
        section_id=entry.section_id,
        paragraph_id=paragraph_id,
        page_number=entry.page_number,
        is_display_formula=entry.is_formula,
        provenance=list(entry.provenance),
        region_meta=entry.region_meta,
    )


def test_append_returns_index_and_keeps_side_channels_inline():
    asm = DocumentAssembler()
    prov = [Provenance(page_no=1, bbox=(0, 0, 1, 1))]
    meta = {"font_size": 10.0}

    idx0 = asm.append("body", 1, 3, True, provenance=prov, region_meta=meta)
    idx1 = asm.append("$$x$$", 1, 3, False, is_formula=True)

    assert (idx0, idx1) == (0, 1)
    assert len(asm) == 2
    # Side-channels are carried on the entry itself — no parallel arrays.
    assert asm.entries[0].provenance == prov
    assert asm.entries[0].region_meta == meta
    # append() copies the provenance list so later caller mutation cannot leak.
    prov.append(Provenance(page_no=2))
    assert asm.entries[0].provenance != prov
    # Defaults for the formula entry.
    assert asm.entries[1].provenance == []
    assert asm.entries[1].region_meta is None
    assert asm.entries[1].is_formula is True


def test_segmentable_texts_and_count():
    asm = DocumentAssembler()
    asm.append("first body", None, 1, True)
    asm.append("$$formula$$", None, 1, False, is_formula=True)
    asm.append("second body", None, 2, True)

    assert asm.segmentable_count == 2
    assert asm.segmentable_texts == ["first body", "second body"]


def test_emit_validates_segment_count():
    asm = DocumentAssembler()
    asm.append("a", None, 1, True)
    asm.append("b", None, 1, True)

    with pytest.raises(ValueError, match="Expected 2 segment lists, got 1"):
        asm.emit(
            [["a."]],
            sentence_factory=_factory,
            sentence_counter=1,
            paragraph_counter=0,
        )


def test_emit_splits_segmented_passes_through_and_tracks_ids():
    asm = DocumentAssembler()
    asm.append("Body one. Body two.", 1, 5, True)
    asm.append("$$E=mc^2$$", 1, 5, False, is_formula=True)

    sentences, next_sc, next_pc = asm.emit(
        [["Body one.", "Body two."]],
        sentence_factory=_factory,
        sentence_counter=1,
        paragraph_counter=0,
    )

    assert [s.text for s in sentences] == ["Body one.", "Body two.", "$$E=mc^2$$"]
    assert [s.text_id for s in sentences] == [1, 2, 3]
    # Each deferred entry gets its own paragraph_id, even single-sentence ones.
    assert [s.paragraph_id for s in sentences] == [1, 1, 2]
    assert sentences[2].is_display_formula is True
    assert next_sc == 4
    assert next_pc == 2
    # last_text_id: one slot per entry, holding the last emitted text_id.
    assert asm.last_text_id == [2, 3]


def test_emit_skips_empty_segments_and_records_none_when_entry_emits_nothing():
    asm = DocumentAssembler()
    asm.append("all blank", None, 1, True)
    asm.append("kept", None, 1, True)

    sentences, next_sc, next_pc = asm.emit(
        [["  ", ""], ["kept."]],
        sentence_factory=_factory,
        sentence_counter=1,
        paragraph_counter=0,
    )

    assert [s.text for s in sentences] == ["kept."]
    # First entry produced no sentence -> None; paragraph counter still advanced.
    assert asm.last_text_id == [None, 1]
    assert next_sc == 2
    assert next_pc == 2


def test_emit_invokes_on_sentence_hook_for_every_sentence():
    asm = DocumentAssembler()
    asm.append("one. two.", None, 1, True)
    asm.append("$$f$$", None, 1, False, is_formula=True)
    seen: list[str] = []

    asm.emit(
        [["one.", "two."]],
        sentence_factory=_factory,
        sentence_counter=1,
        paragraph_counter=0,
        on_sentence=lambda s: seen.append(s.text),
    )

    assert seen == ["one.", "two.", "$$f$$"]


def _emitted(text: str, segments: list[str], styled: str | None) -> list[str]:
    asm = DocumentAssembler()
    asm.append(text, None, 1, True, styled=styled)
    sentences, _, _ = asm.emit(
        [segments], sentence_factory=_factory, sentence_counter=1, paragraph_counter=0
    )
    return [s.text for s in sentences]


@pytest.mark.parametrize(
    ("first", "number", "second"),
    [
        ("Participants were recruited within UK sites.", "16", "Country-specific approval."),
        ("Others kept the kidney.", "5,6", "While it grew, it was scanned."),
        ("We used the short form (DASS-21).", "31–33", "A higher score is worse."),
        ("It fell by 40.5%.", "7", "“Craving” was rated twice."),
        ("It raises the risk of MDD.", "2,3", "In 2021, p < .05 was found."),
        ("It depends on where one lives.", "46,47", ""),
        ("It supports regular activity.", "10 11", "Findings of a review differ."),
        ("It converged on one position.", "5 7–9", ""),
    ],
)
def test_a_sentence_ends_after_its_raised_citation_number(first, number, second):
    """The number is set right after the full stop, so the segmenter sees no space there."""
    text = f"{first}{number} {second}".strip()
    markup = f"{first}<sup>{number}</sup> {second}".strip().replace("p < ", "<i>p</i> &lt; ")
    expected = [s for s in (first + number, second) if s]

    for segments in ([text], [first, f"{number} {second}"], expected):
        assert _emitted(text, segments, markup) == expected
    # The bold and italic of a font around the number do not matter.
    assert _emitted(text, [text], markup.replace("<sup>", "<b><i><sup>")) == expected
    # Each number of a list can be raised by itself.
    alone = markup.replace(number, number.replace(" ", "</sup> <sup>"))
    assert _emitted(text, [text], alone) == expected


@pytest.mark.parametrize(
    "markup",
    [
        # The number is on the line, whether or not another one is raised.
        "Analysis was performed in SPSS ver.26 (IBM Corp., Armonk).",
        "In m<sup>2</sup>, Exp.1 Group A was older than Exp.2 Group B.",
        "Es folgt aus Art.5 Abs.1 Satz 2 GG und gilt.",
        "Get the data at doi.org/10.5334/joc.80 Specificity of motor plans.",
        # A shortened word or an initial does not end the sentence.
        "As shown by Smith et al.<sup>16</sup> Among others, it holds.",
        "Martin Smith Jr.<sup>1</sup> Mary Jones<sup>2</sup> and Ann Lee",
        "Müller A.<sup>1</sup> Meyer, M.Sc.<sup>2</sup> Schmidt and others",
        # The next word does not open a sentence.
        "It was kept at the sites.<sup>16</sup> and moved later.",
        # The number behind the raised one opens the next sentence.
        "It was seen in vivo.<sup>16</sup> 24 Participants came.",
    ],
)
def test_a_number_that_ends_no_sentence_makes_no_break(markup):
    text = markup.replace("<sup>", "").replace("</sup>", "")

    assert _emitted(text, [text], markup) == [text]


@pytest.mark.parametrize(
    ("styled", "expected"),
    [
        # Addresses with their numbers. No space is printed before the 3.
        (
            "<sup>1</sup> Univ A, Oslo. <sup>2</sup> Univ B, Rome.<sup>3</sup> Univ C, Bonn.",
            ["1 Univ A, Oslo.", "2 Univ B, Rome.", "3 Univ C, Bonn."],
        ),
        # A new page can begin with the citation of a sentence before it.
        (
            "<sup>16</sup> Later came more. <sup>2</sup> It was done in Rome.<sup>3</sup> We agree.",
            ["16 Later came more.", "2 It was done in Rome.3", "We agree."],
        ),
    ],
)
def test_in_a_list_that_counts_on_a_raised_number_belongs_to_the_words_behind_it(styled, expected):
    text = styled.replace("<sup>", "").replace("</sup>", "")
    segments = re.split(r"(?<=\.)\s?(?=\d)|(?<=\d)\s(?=We)", text)

    assert _emitted(text, segments, styled) == expected


def test_a_raised_number_changes_no_segments_that_are_not_the_text():
    segments = ["Recruited in UK sites.16 Country", "approval was given."]
    text = "Recruited in UK sites.16 Country\napproval, as was given."

    assert _emitted(text, segments, text.replace("16", "<sup>16</sup>")) == segments


def test_last_text_id_initialised_empty_before_emit():
    # create_content_sections (footnote path) may consult last_text_id even
    # when emit never ran (nothing deferred). It must be a list, not unset.
    assert DocumentAssembler().last_text_id == []


def test_build_sections_text_groups_and_joins_by_section():
    sentences = [
        PaperSentence(text_id=1, text="a1", section_id=1, paragraph_id=1),
        PaperSentence(text_id=2, text="a2", section_id=1, paragraph_id=1),
        PaperSentence(text_id=3, text="b1", section_id=2, paragraph_id=2),
    ]
    assert DocumentAssembler.build_sections_text(sentences) == {1: "a1 a2", 2: "b1"}


def test_append_normalizes_unicode_to_nfc():
    assembler = DocumentAssembler()
    assembler.append("Garci\u0301a", None, 1, True)
    assert assembler.entries[0].text == "García"


@pytest.mark.parametrize(
    ("segments", "expected"),
    [
        # Inside a word: the model breaks where no space is printed.
        (
            ["We used Huatuo", "GPT-o1 here. ", "HuatuoGPT-o1 ran."],
            ["We used HuatuoGPT-o1 here.", "HuatuoGPT-o1 ran."],
        ),
        (["Hypothesis 3", "a. ", "T", "he end."], ["Hypothesis 3a.", "The end."]),
        (["Figures 2", "A–C show it."], ["Figures 2A–C show it."]),
        (["in atypical forms", "15,73-78 (Table 2)."], ["in atypical forms15,73-78 (Table 2)."]),
        # No space, and yet a new sentence, line or item.
        (["A poor outcome.14", "We think so."], ["A poor outcome.14", "We think so."]),
        (["It holds.11–13", "A later survey."], ["It holds.11–13", "A later survey."]),
        (["BJK: Writing", "PAA: Funding"], ["BJK: Writing", "PAA: Funding"]),
        (["Kampala, Uganda", "6 Pukka Services"], ["Kampala, Uganda", "6 Pukka Services"]),
        # A number with a point in it is no item, and the number of a note opens its text.
        (["See RealConsent", "2.0 Facilitators."], ["See RealConsent2.0 Facilitators."]),
        (["1", "Of course, it may."], ["1Of course, it may."]),
        (["2 ", "Univ A, Norland"], ["2 Univ A, Norland"]),
        # The letter of a panel opens the sentence behind it.
        (
            ["(D) ", "Response times. ", "(E) ", "Accuracy."],
            ["(D) Response times.", "(E) Accuracy."],
        ),
        # Every other limit stays.
        (["Results ", "We found 3 ", "of 4."], ["Results", "We found 3", "of 4."]),
        (["It ended.", "Then it began."], ["It ended.", "Then it began."]),
    ],
)
def test_a_limit_inside_a_word_or_behind_a_panel_letter_is_no_sentence_limit(segments, expected):
    assert _emitted("".join(segments), segments, None) == expected

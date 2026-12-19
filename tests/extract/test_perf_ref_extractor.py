"""Regression tests for Fix 1B reference-extraction short-circuits and indexing."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd

from bibr.extract.ref_extractor import (
    ReferenceExtractor,
    _distinct_count,
    _map_bib_text_ids,
    _restore_container_dehyphenation,
    _run_on_length,
)
from bibr.extract.ref_line_stream import LineStream, StreamLine, StreamSegmentation
from bibr.paper import PaperReference
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    ReferenceSegmentationAttempt,
)


def _dummy_contents(pdf_uri_links=None) -> PaperContents:
    return PaperContents(
        sections=[
            PaperSection(
                section_id=1,
                header="References",
                level=1,
                parent_section_id=None,
                section_type=CanonicalSection.REFERENCES,
            )
        ],
        sentences=[],
        tables=[],
        links=[],
        sections_text="",
        pdf_uri_links=pdf_uri_links or [],
    )


def test_geom_tagger_short_circuits_line_stream_without_doi_links() -> None:
    contents = _dummy_contents(
        pdf_uri_links=[{"page": 1, "uri": "https://example.org", "bbox": [0, 0, 10, 10]}]
    )
    ex = ReferenceExtractor(contents, llm_client=MagicMock())
    ex._segmentation_attempts.append(
        ReferenceSegmentationAttempt("geom_tagger", ((0, 20),), 1, True, ("final",))
    )
    ref = "Smith, J. (2020). A study title. Journal, 1, 1-2."
    with (
        patch("bibr.extract.ref_extractor.build_line_stream") as m_build,
        patch("bibr.extract.ref_extractor.stream_probabilities") as m_probs,
        patch("bibr.extract.ref_extractor.segment_line_stream") as m_seg,
        patch("bibr.extract.ref_extractor.segmentation_quality") as m_qual,
    ):
        choice = ex._line_stream_choice(pd.DataFrame(), ref, [ref])

    assert choice is not None
    assert choice.selected is False
    assert choice.ref_strings == [ref]
    assert choice.link_dois == [None]
    assert ex._segmentation_attempts[-1].reason_flags == ("tagger_final",)
    m_build.assert_not_called()
    m_probs.assert_not_called()
    m_seg.assert_not_called()
    m_qual.assert_not_called()


def test_geom_tagger_still_borrows_link_dois_without_running_gbm_or_quality() -> None:
    doi_links = [{"page": 1, "uri": "https://doi.org/10.1234/abc", "bbox": [10, 10, 90, 20]}]
    contents = _dummy_contents(pdf_uri_links=doi_links)
    ex = ReferenceExtractor(contents, llm_client=MagicMock())
    ex._segmentation_attempts.append(
        ReferenceSegmentationAttempt("geom_tagger", ((0, 20),), 1, True, ("final",))
    )
    ref = "Smith, J. (2020). A study title. Journal, 1, 1-2."
    stream = LineStream(
        lines=[
            StreamLine(
                text=ref,
                page=1,
                bbox=(10.0, 10.0, 90.0, 20.0),
                region=0,
                region_label="text",
                region_first=True,
                link_dois=["10.1234/abc"],
            )
        ]
    )
    with (
        patch("bibr.extract.ref_extractor.build_line_stream", return_value=stream) as m_build,
        patch("bibr.extract.ref_extractor.stream_probabilities") as m_probs,
        patch("bibr.extract.ref_extractor.segment_line_stream") as m_seg,
        patch("bibr.extract.ref_extractor.segmentation_quality") as m_qual,
    ):
        choice = ex._line_stream_choice(pd.DataFrame(), ref, [ref])

    assert choice is not None
    assert choice.selected is False
    assert choice.link_dois == ["10.1234/abc"]
    m_build.assert_called_once()
    m_probs.assert_not_called()
    m_seg.assert_not_called()
    m_qual.assert_not_called()


def test_distinct_count_buckets_by_year_set_exact() -> None:
    segs = [
        "Smith, J. (2020). Deep learning for science. Nature, 10, 1-10.",
        "Smith, J. (2020). Deep learning for science. Nature, 10, 1-10!",  # near-dup same year
        "Smith, J. (2021). Deep learning for science. Nature, 10, 1-10.",  # different year -> distinct
        "Jones, K. (2019). Another unrelated paper. Science, 5, 20-30.",
        "   ",  # empty key ignored
    ]
    assert _distinct_count(segs) == 3


def test_map_bib_text_ids_handles_duplicates_and_taken_rows() -> None:
    contents = PaperContents(
        sections=[
            PaperSection(
                section_id=1,
                header="References",
                level=1,
                parent_section_id=None,
                section_type=CanonicalSection.REFERENCES,
            )
        ],
        sentences=[
            PaperSentence(
                text_id=10,
                text="Smith (2020). Shared Title Here. J1.",
                section_id=1,
                paragraph_id=1,
            ),
            PaperSentence(
                text_id=20,
                text="Jones (2021). Shared Title Here. J2.",
                section_id=1,
                paragraph_id=2,
            ),
            PaperSentence(
                text_id=30,
                text="Brown (2019). Unique Paper Title. J3.",
                section_id=1,
                paragraph_id=3,
            ),
        ],
        tables=[],
        links=[],
        sections_text="",
    )
    refs = [
        PaperReference(
            bib_id=1,
            title="Shared Title Here",
            authors="Smith",
            year=2020,
            container="J1",
            volume="1",
            first_page="1",
        ),
        PaperReference(
            bib_id=2,
            title="Shared Title Here",
            authors="Jones",
            year=2021,
            container="J2",
            volume="2",
            first_page="2",
        ),
        PaperReference(
            bib_id=3,
            title="Unique Paper Title",
            authors="Brown",
            year=2019,
            container="J3",
            volume="3",
            first_page="3",
        ),
    ]
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [10, 20, 30]


# --- a tagger answer with a run of entries read as one segment -----------------------


def _entry(n: int) -> str:
    return f"Family{n} AB, Other{n} CD. {1990 + n}. Study number {n} of the series. J Exampl {n}:10-19."


def test_run_on_length_reads_a_long_multi_year_segment_as_a_run() -> None:
    singles = [_entry(n) for n in range(1, 7)]
    run = " ".join(_entry(n) for n in range(7, 25))
    assert _run_on_length([*singles, run]) == len(run)
    # Ordinary lists, and lists too short to have a typical entry.
    assert _run_on_length(singles) is None
    assert _run_on_length([singles[0], run]) is None
    # One long entry (a consortium's author list) prints one year.
    consortium = "Family1 AB, " + ", ".join(f"Member{n} X" for n in range(150)) + ". 2020. Title."
    assert len(consortium) > 900
    assert _run_on_length([*singles, consortium]) is None
    # Long, but not far beyond the list's typical entry.
    long_entries = [" ".join(_entry(n) for n in range(m, m + 4)) for m in range(1, 30, 4)]
    assert _run_on_length(long_entries) is None


def _run_on_choice(stream_entries: list[str], cascade: list[str]):
    ex = ReferenceExtractor(_dummy_contents(), llm_client=MagicMock())
    ex._segmentation_attempts.append(
        ReferenceSegmentationAttempt(
            "geom_tagger", tuple((0, 1) for _ in cascade), len(cascade), True, ("final",)
        )
    )
    segmentation = MagicMock()
    segmentation.text = "\n".join(stream_entries)
    segmentation.section_key = segmentation.text
    segmentation.reason_flags = ()
    stream = MagicMock()
    stream.rotated = False
    stream.lines = []
    with (
        patch("bibr.extract.ref_extractor.build_line_stream", return_value=stream),
        patch("bibr.extract.ref_extractor.stream_probabilities", return_value=[]),
        patch("bibr.extract.ref_extractor.segment_line_stream", return_value=segmentation),
        patch("bibr.extract.ref_extractor.segmentation_quality", return_value=0.8),
        patch("bibr.extract.ref_extractor.link_dois_for_segments", return_value=[None] * 99),
        patch.object(
            ex,
            "_post_process_stream_entries",
            return_value=(stream_entries, False, [None] * len(stream_entries), 0),
        ),
    ):
        choice = ex._line_stream_choice(pd.DataFrame(), "\n".join(cascade), cascade)
    return ex, choice


def test_tagger_run_on_lets_the_line_stream_stand_in() -> None:
    entries = [_entry(n) for n in range(1, 25)]
    cascade = [*entries[:6], " ".join(entries[6:])]

    ex, choice = _run_on_choice(entries, cascade)

    assert choice is not None and choice.selected is True
    assert choice.ref_strings == entries
    assert ex._segmentation_attempts[-1].reason_flags[0] == "tagger_run_on"
    assert ex._segmentation_attempts[-1].selected is True


def test_tagger_run_on_keeps_the_tagger_when_the_stream_does_not_resolve_it() -> None:
    entries = [_entry(n) for n in range(1, 25)]
    run = " ".join(entries[6:])
    cascade = [*entries[:6], run]
    # More entries, but the run itself is still one entry of the stream.
    unresolved = [*entries[:3], "A short stray line.", *entries[3:6], run]

    ex, choice = _run_on_choice(unresolved, cascade)

    assert choice is not None and choice.selected is False
    assert choice.ref_strings == cascade
    assert ex._segmentation_attempts[-1].reason_flags[0] == "tagger_run_on"


def test_post_process_stream_entries_drops_carried_over_duplicates() -> None:
    ex = ReferenceExtractor(_dummy_contents(), llm_client=MagicMock())
    entries = (
        "Goris, J., Braem, S., & Todd, J. (2022). Reduced primacy bias in autism. "
        "Journal of Neuroscience, 42, 3989–3999. Goschke, T. (2000). 14 Intentional "
        "Reconfiguration and Involuntary Persistence in Task Set Switching.",
        "Goschke, T. (2000). 14 Intentional Reconfiguration and Involuntary Persistence "
        "in Task Set Switching. Control of Cognitive Processes, 18, 331.",
    )
    seg = StreamSegmentation(
        entries=entries,
        text="\n".join(entries),
        spans=(),
        numbered=(False, False),
        numbered_style=False,
        link_dois=(None, None),
        section_key="",
        reason_flags=(),
    )
    out, _, _, added = ex._post_process_stream_entries(seg)
    assert added == 0
    assert out == [
        (
            "Goris, J., Braem, S., & Todd, J. (2022). Reduced primacy bias in autism. "
            "Journal of Neuroscience, 42, 3989–3999."
        ),
        entries[1],
    ]


def test_restore_container_dehyphenation_uses_source_ref_text() -> None:
    refs = [
        PaperReference(
            bib_id=1,
            title="Communication Rights",
            authors="Abad, L.",
            year=2021,
            container="Hand-book of Communication Rights",
            volume=None,
            first_page="47",
        ),
        PaperReference(
            bib_id=2,
            title="Cross-Cultural Study",
            authors="Lee, K.",
            year=2020,
            container="Cross-Cultural Psychology",
            volume="12",
            first_page="1",
        ),
    ]
    source_text = (
        "Abad, L. (2021). Communication Rights. Handbook of Communication Rights, 47-56.\n"
        "Lee, K. (2020). Cross-Cultural Study. Cross-Cultural Psychology, 12, 1-9."
    )
    _restore_container_dehyphenation(refs, source_text)
    assert refs[0].container == "Handbook of Communication Rights"
    assert refs[1].container == "Cross-Cultural Psychology"

"""Tagged citations take precedence over numeric guesses within the same span."""

import pytest

from bibr.clients.skipped import SkippedLlmClient
from bibr.config import snapshot_settings
from bibr.paper_contents import PaperXref
from bibr.pipeline.stages.post_parse import post_parse
from bibr.structure.citation_linker import detect_bib_xrefs_with_receipt
from tests.structure.test_printed_citation_numbering import _bibliography
from tests.test_citation_linker import _sections_with_refs, _sent
from tests.test_jats_native import _parse, _segment


def _xref(rid, text):
    return f'<xref ref-type="bibr" rid="{rid}">{text}</xref>'


def _ref_list(name, labels):
    entries = []
    for pos, label in enumerate(labels, 1):
        marker = f"<label>{label}</label>" if label else ""
        entries.append(
            f'<ref id="{name}{pos}">{marker}<element-citation>'
            f"<article-title>{name} paper {pos}</article-title>"
            "<year>2021</year></element-citation></ref>"
        )
    return f"<ref-list><title>{name}</title>{''.join(entries)}</ref-list>"


def _article(citations, lists):
    xml = f"""<article>
    <front><article-meta><title-group><article-title>Studies</article-title></title-group></article-meta></front>
    <body><sec><title>Results</title><p>Included studies {citations}.</p></sec></body>
    <back>{lists}</back></article>"""
    return _segment(_parse(xml.encode()))


@pytest.mark.parametrize(
    ("citations", "cited"),
    [
        (f"[{_xref('Study1', 1)}, {_xref('Study2', 2)}]", [1, 2]),
        (f"[{_xref('Study1 Study2', '1, 2')}]", [1, 2]),
        (f"[{_xref('Study1', 1)}–{_xref('Study2', 2)}]", [1, 2]),
        (f"[{_xref('Study1', 1)}, {_xref('Study2', 2)}] and [{_xref('Study1', 1)}]", [1, 2, 1]),
    ],
)
@pytest.mark.parametrize("labels", [[1, 2], [None, None]])
async def test_second_list_does_not_cite_the_first_list(citations, cited, labels):
    contents = _article(citations, _ref_list("Background", labels) + _ref_list("Study", labels))
    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False
    paper = await post_parse(
        contents, "studies.xml", "studies", llm_client=SkippedLlmClient(), settings=settings
    )
    titles = {r.bib_id: r.title for r in paper.metadata.references}
    bib = [x for x in paper.contents.xrefs if x.xref_type == "bib"]
    assert [(titles[x.xref_id], x.tier) for x in bib] == [
        (f"Study paper {number}", "native") for number in cited
    ]
    receipt = paper.contents.citation_receipt
    assert receipt.unique_linked_bib_fraction == 0.5
    assert all(c.style == "native" for c in receipt.candidates)


@pytest.mark.parametrize(
    ("citations", "lists", "expected"),
    [
        # A comma list has no implicit range.
        (f"[{_xref('A1', 1)}, 2, {_xref('A3', 3)}]", _ref_list("A", [1, 2, 3]), [1, 3]),
        # Endpoints must match their own printed numbers, in their own spans.
        (f"[{_xref('A3', 1)}–{_xref('A1', 3)}]", _ref_list("A", [1, 2, 3]), [3, 1]),
        (f"[{_xref('A1 A3', '1-3')}]", _ref_list("A", [1, 2, 3]), [1, 3]),
        (f"[{_xref('A1', 1)}-3]", _ref_list("A", [1, 2, 3]), [1]),
        # Both endpoints agree by position but come from different lists.
        (
            f"[{_xref('A1', 1)}–{_xref('B2', 3)}]",
            _ref_list("A", [1]) + _ref_list("B", [2, 3]),
            [1, 3],
        ),
        # Both endpoints refer to the second of two restarted lists.
        (
            f"[{_xref('B1', 1)}–{_xref('B3', 3)}]",
            _ref_list("A", [1, 2, 3]) + _ref_list("B", [1, 2, 3]),
            [4, 6],
        ),
        # Ambiguous interior labels must not fall back to their positions.
        (f"[{_xref('A1', 1)}–{_xref('A4', 4)}]", _ref_list("A", [1, 2, 2, 4]), [1, 4]),
        (f"[{_xref('a1', 1)}–{_xref('a4', 4)}]", _ref_list("a", [1, 2, 2, 4]), [1, 4]),
    ],
)
async def test_only_confirmed_ranges_gain_inferred_links(citations, lists, expected):
    contents = _article(citations, lists)
    links, receipt = await detect_bib_xrefs_with_receipt(
        contents.sentences,
        contents.sections,
        contents.native_references,
        existing_bib_xrefs=contents.native_bib_xrefs,
        rule_tier3=True,
    )
    assert [(x.xref_id, x.tier) for x in links] == [(n, "native") for n in expected]
    assert all(c.style == "native" for c in receipt.candidates)


@pytest.mark.parametrize(
    "citations",
    [
        f"[{_xref('A1', 1)} – {_xref('A3', 3)}, 4, 5-7]",
        f"{_xref('A1', '[1')}-{_xref('A3', '3]')}",
    ],
)
async def test_only_the_confirmed_range_is_filled_and_recorded(citations):
    contents = _article(citations, _ref_list("A", range(1, 8)))
    links, receipt = await detect_bib_xrefs_with_receipt(
        contents.sentences,
        contents.sections,
        contents.native_references,
        existing_bib_xrefs=contents.native_bib_xrefs,
    )
    assert [(x.xref_id, x.tier) for x in links] == [(1, "native"), (3, "native"), (2, "numeric")]
    assert receipt.unique_linked_bib_fraction == 3 / 7
    inferred = [c for c in receipt.candidates if c.style == "numeric"]
    assert len(inferred) == 1
    assert inferred[0].bib_ids == (2,)
    assert contents.sentences[0].text[inferred[0].start : inferred[0].end] == inferred[0].raw


@pytest.mark.parametrize(
    ("group", "labels", "style"),
    [
        ("[3-5]", [3, 4, 5, 6], "numeric"),
        ("[3–6]", [3, 5, 6, 7], "numeric"),  # Ref 4 was dropped.
        ("(3-5)", [3, 4, 5, 6], "paren-numeric"),
    ],
)
async def test_tagged_ranges_use_the_printed_number_mapping(group, labels, style):
    refs, rows = _bibliography(labels)
    body = [
        _sent(1, f"Results {group} agree."),
        _sent(2, "Earlier trials (3) held."),
        _sent(3, "Other sources (5) agreed."),
    ]
    native = []
    for bib_id in (1, 3):
        text = str(labels[bib_id - 1])
        start = body[0].text.index(text)
        native.append(PaperXref(bib_id, "bib", text, 1, "native", start, start + len(text)))
    links, receipt = await detect_bib_xrefs_with_receipt(
        body + rows, _sections_with_refs(), refs, existing_bib_xrefs=native
    )
    assert [(x.xref_id, x.tier) for x in links if x.text_id == 1] == [
        (1, "native"),
        (3, "native"),
        (2, style),
    ]
    assert [c.bib_ids for c in receipt.candidates if c.text_id == 1 and c.style == style] == [(2,)]


async def test_invalid_native_target_still_blocks_a_positional_guess():
    refs, rows = _bibliography([1, 2, 3])
    body = _sent(1, "Results [2] agree.")
    start = body.text.index("2")
    links, receipt = await detect_bib_xrefs_with_receipt(
        [body, *rows],
        _sections_with_refs(),
        refs,
        existing_bib_xrefs=[PaperXref(99, "bib", "2", 1, "native", start, start + 1)],
    )
    assert links == []
    assert not any(c.accepted for c in receipt.candidates)


@pytest.mark.parametrize("group", ["[1-{digits}]", "[{digits}-3]", "[1, {digits}]"])
async def test_oversized_numeric_markers_do_not_abort_native_linking(group):
    refs, rows = _bibliography([1, 2, 3])
    body = _sent(1, "Results [1-3] and " + group.format(digits="9" * 5000) + ".")
    links, _ = await detect_bib_xrefs_with_receipt(
        [body, *rows],
        _sections_with_refs(),
        refs,
        existing_bib_xrefs=[
            PaperXref(1, "bib", "1", 1, "native", 9, 10),
            PaperXref(3, "bib", "3", 1, "native", 11, 12),
        ],
    )
    assert [(x.xref_id, x.tier) for x in links] == [(1, "native"), (3, "native"), (2, "numeric")]


@pytest.mark.parametrize("labels", [[3, 4, 5, 6], ["[3]", "[4]", "[5]", "[6]"]])
async def test_offset_xml_labels_drive_range_and_untagged_markers(labels):
    contents = _article(
        f"[{_xref('a1', 3)}–{_xref('a3', 5)}] and [6]",
        _ref_list("a", labels),
    )
    refs = contents.native_references
    links, _ = await detect_bib_xrefs_with_receipt(
        contents.sentences,
        contents.sections,
        refs,
        existing_bib_xrefs=contents.native_bib_xrefs,
    )
    assert [(link.contents, refs[link.xref_id - 1].title) for link in links] == [
        ("3", "a paper 1"),
        ("5", "a paper 3"),
        ("[3–5]", "a paper 2"),
        ("[6]", "a paper 4"),
    ]
    text_by_id = {sent.text_id: sent.text for sent in contents.sentences}
    assert all(ref.title in text_by_id[ref.text_id] for ref in refs)


async def test_do_not_bridge_nested_reference_lists_in_the_same_section():
    lists = _ref_list("A", [1]) + _ref_list("B", [2, 3])
    contents = _article(f"[{_xref('A1', 1)}–{_xref('B2', 3)}]", f"<ref-list>{lists}</ref-list>")
    links, _ = await detect_bib_xrefs_with_receipt(
        contents.sentences,
        contents.sections,
        contents.native_references,
        existing_bib_xrefs=contents.native_bib_xrefs,
    )
    assert [(link.xref_id, link.tier) for link in links] == [(1, "native"), (3, "native")]


async def test_untagged_marker_with_restarted_labels_stays_unresolved():
    contents = _article(
        f"[{_xref('B1', 1)}] and [2]", _ref_list("A", [1, 2]) + _ref_list("B", [1, 2])
    )
    links, _ = await detect_bib_xrefs_with_receipt(
        contents.sentences,
        contents.sections,
        contents.native_references,
        existing_bib_xrefs=contents.native_bib_xrefs,
    )
    assert [(link.xref_id, link.tier) for link in links] == [(3, "native")]


@pytest.mark.parametrize("dropped", [False, True])
async def test_inline_numbers_restart_in_plain_text_ref_lists(monkeypatch, dropped):
    from unittest.mock import MagicMock

    import pandas as pd

    from bibr.extract.ref_extractor import ReferenceExtractor

    def plain(name):
        return (
            "<ref-list>"
            + "".join(
                f'<ref id="{name}{i}"><mixed-citation>[{i}] Smith, J. (2020). {name} work {i}. Press.</mixed-citation></ref>'
                for i in (1, 2, 3)
            )
            + "</ref-list>"
        )

    contents = _article(f"[{_xref('A1', 1)}–{_xref('A3', 3)}] and [2]", plain("A") + plain("B"))
    ner = MagicMock()
    ner.parse_batch.return_value = [
        {"year": "2020"}
        if dropped and name == "B" and i == 2
        else {"year": "2020", "title": f"{name} work {i}", "authors": "Smith, J."}
        for name in "AB"
        for i in (1, 2, 3)
    ]
    monkeypatch.setattr("bibr.extract.ref_extractor._get_ner_parser", lambda *_: ner)
    extractor = ReferenceExtractor(contents, llm_client=SkippedLlmClient(), parse_strategy="ner")
    refs = await extractor.extract(pd.DataFrame({"text": contents.native_ref_strings}))
    links, _ = await detect_bib_xrefs_with_receipt(
        contents.sentences,
        contents.sections,
        refs,
        existing_bib_xrefs=contents.native_bib_xrefs,
    )
    assert [(link.xref_id, link.tier) for link in links] == [(1, "native"), (3, "native")]

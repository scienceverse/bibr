"""Character spans of xrefs, links and expressions within text[].text."""

from __future__ import annotations

from types import SimpleNamespace

from bibr.export.spans import SpanLocator, equation_span, url_span, verified_span, xref_span


def _xref(text_id, contents, start=None, end=None):
    return SimpleNamespace(text_id=text_id, contents=contents, start=start, end=end)


def test_a_recorded_span_is_used_when_it_covers_the_printed_reference():
    texts = {1: "Study 1 showed it.1 Later work2 agreed."}
    locator = SpanLocator(texts, shared=True)
    # A superscript "1": locating "1" would hit "Study 1"; the detector's span wins.
    assert xref_span(locator, texts, _xref(1, "1", 18, 19)) == (18, 19)


def test_a_stale_recorded_span_falls_back_to_locating_the_contents():
    texts = {1: "As shown in Table 2, it rose."}
    locator = SpanLocator(texts, shared=True)
    assert xref_span(locator, texts, _xref(1, "Table 2", 0, 3)) == (12, 19)


def test_whitespace_in_the_sentence_does_not_block_location():
    texts = {1: "See (Smith,  2020) for details."}
    locator = SpanLocator(texts, shared=True)
    start, end = xref_span(locator, texts, _xref(1, "(Smith, 2020)")) or (0, 0)
    assert texts[1][start:end] == "(Smith,  2020)"


def test_targets_of_one_citation_share_its_span():
    texts = {1: "Prior work [1, 2] agrees."}
    locator = SpanLocator(texts, shared=True)
    first = xref_span(locator, texts, _xref(1, "[1, 2]"))
    second = xref_span(locator, texts, _xref(1, "[1, 2]"))
    assert first == second == (11, 17)


def test_a_footnote_reference_is_never_located():
    """Its mark is not in the text, so a search for "1" would find the 1 of a
    citation or a statistic."""
    texts = {1: "It replicated prior work [1] in 2021."}
    locator = SpanLocator(texts, shared=True)
    foot = SimpleNamespace(text_id=1, contents="1", start=None, end=None, xref_type="foot")
    assert xref_span(locator, texts, foot) is None


def test_stripped_and_flattened_superscript_xrefs_never_anchor_onto_ordinary_numbers():
    from bibr.paper_contents import PaperXref
    from bibr.structure.citation_linker import reanchor_xrefs

    # Empty recorded span (from strip_citation_superscripts) returns None, never hits "12".
    texts = {1: "We tested 12 mice and saw effects."}
    locator = SpanLocator(texts, shared=True)
    stripped = SimpleNamespace(text_id=1, contents="1", start=22, end=22, xref_type="bib")
    assert xref_span(locator, texts, stripped) is None

    # Flattened superscript "1" re-anchors onto "effects1", not the "1" inside "12 mice".
    final = {1: "We tested 12 mice and saw effects1."}
    xref = PaperXref(
        xref_id=1,
        xref_type="bib",
        contents="1",
        text_id=1,
        start=38,  # shifted from pre-finalize text
        end=39,
        tier="flattened-superscript",
    )
    reanchor_xrefs([xref], final)
    assert (xref.start, xref.end) == (33, 34)
    assert final[1][xref.start : xref.end] == "1"

    # Even with no recorded span, flattened-superscript never falls back to "12 mice".
    locator2 = SpanLocator(texts, shared=True)
    unrecorded = SimpleNamespace(
        text_id=1, contents="1", start=None, end=None, xref_type="bib", tier="flattened-superscript"
    )
    assert xref_span(locator2, texts, unrecorded) is None


def test_unlocatable_items_stay_null():
    texts = {1: "[equation]"}
    locator = SpanLocator(texts, shared=True)
    assert xref_span(locator, texts, _xref(1, "Table 9")) is None
    assert xref_span(locator, texts, _xref(2, "Table 9")) is None  # unknown sentence
    assert verified_span("abc", 2, 9, "c") is None


def test_links_locate_their_visible_text_or_their_wrapped_url():
    texts = {
        1: "Data are on OSF at https://osf.io/ ab12c.",
        2: "Download the data here.",
    }
    locator = SpanLocator(texts, shared=False)
    wrapped = SimpleNamespace(text_id=1, link_text=None)
    start, end = url_span(locator, wrapped, "https://osf.io/ab12c") or (0, 0)
    assert texts[1][start:end] == "https://osf.io/ ab12c"
    named = SimpleNamespace(text_id=2, link_text="data")
    assert url_span(locator, named, "https://example.org") == (13, 17)


def test_expressions_locate_across_printed_spellings():
    texts = {1: "It held, t (28)= 2.10, p <= .04, and again t(28) = 2.10."}
    locator = SpanLocator(texts, shared=False)

    def eq(lhs, df, comp, rhs):
        return SimpleNamespace(text_id=1, lhs=lhs, df=df, comp=comp, rhs=rhs)

    first = equation_span(locator, eq("t", "28", "=", "2.10"))
    p_value = equation_span(locator, eq("p", "", "≤", ".04"))
    second = equation_span(locator, eq("t", "28", "=", "2.10"))
    assert [texts[1][a:b] for a, b in (first, p_value, second)] == [
        "t (28)= 2.10",
        "p <= .04",
        "t(28) = 2.10",
    ]
    assert equation_span(locator, eq("t", "28", "=", "2.10")) is None  # no third occurrence


def test_expression_spans_follow_late_clean_up_and_stop_at_the_value():
    # Late clean-up prints the parsed "10 − 6" as "10 −6", and "n = 5" is not
    # the start of "n = 5–6".
    texts = {1: "Pools (n = 5–6) and brains (n = 5), OR = 2.4, p = 9.62 × 10 −6."}
    locator = SpanLocator(texts, shared=False)

    def eq(lhs, df, comp, rhs):
        return SimpleNamespace(text_id=1, lhs=lhs, df=df, comp=comp, rhs=rhs)

    spans = [
        equation_span(locator, eq("n", "", "=", "5–6")),
        equation_span(locator, eq("n", "", "=", "5")),
        equation_span(locator, eq("p", "", "=", "9.62 × 10 − 6")),
    ]
    assert [texts[1][a:b] for a, b in spans] == ["n = 5–6", "n = 5", "p = 9.62 × 10 −6"]
    assert spans[1][0] == texts[1].index("n = 5)")


def test_a_name_read_with_spaces_is_located_where_printed_without_them():
    # The extractor reads MathML's η_p^2 as "η p 2", which late clean-up
    # prints as "ηp2".
    texts = {
        1: "Recall improved, F(2, 356) = 14.2, ηp2 =.07, but not by condition.",
        2: "It held, η p 2 = .07, and again, ηp2 = .07.",
        3: "The others = .4, and r s = .4.",
    }
    locator = SpanLocator(texts, shared=False)

    def eq(text_id, lhs, rhs):
        return SimpleNamespace(text_id=text_id, lhs=lhs, df="", comp="=", rhs=rhs)

    def printed(text_id, lhs, rhs):
        span = equation_span(locator, eq(text_id, lhs, rhs))
        return None if span is None else texts[text_id][span[0] : span[1]]

    assert printed(1, "η p 2", ".07") == "ηp2 =.07"
    # Where it is printed as read first, and no place twice
    assert [printed(2, "η p 2", ".07") for _ in range(3)] == ["η p 2 = .07", "ηp2 = .07", None]
    # Printed as read, it is not looked for closer together: not at the
    # "rs = .4" of "others"
    assert equation_span(locator, eq(3, "r s", ".4")) == (21, 29)


def test_an_expression_read_through_a_glitch_is_located_where_it_is_printed():
    # The extractor reads "t(59) 5 0.66, p , .01" as "t(59) = 0.66, p < .01"
    # when asked to repair the text layer; the span is the printed one.
    texts = {
        1: "It held, t(59) 5 0.66, p , .01, and F (1, 20) 4.1, p .03.",
        2: "Then \U0001d440 = 3.2 and \u25a1p\u25a1=\u25a1.04.",
    }
    locator = SpanLocator(texts, shared=False)

    def eq(text_id, lhs, df, comp, rhs):
        return SimpleNamespace(text_id=text_id, lhs=lhs, df=df, comp=comp, rhs=rhs, repaired=True)

    def printed(text_id, lhs, df, comp, rhs):
        span = equation_span(locator, eq(text_id, lhs, df, comp, rhs))
        return None if span is None else texts[text_id][span[0] : span[1]]

    assert printed(1, "t", "59", "=", "0.66") == "t(59) 5 0.66"
    assert printed(1, "p", "", "<", ".01") == "p , .01"
    assert printed(1, "F", "1, 20", "=", "4.1") == "F (1, 20) 4.1"
    assert printed(1, "p", "", "=", ".03") == "p .03"
    assert printed(2, "M", "", "=", "3.2") == "\U0001d440 = 3.2"
    assert printed(2, "p", "", "=", ".04") == "p\u25a1=\u25a1.04"


def test_a_repaired_expression_is_not_placed_where_another_row_is_printed():
    texts = {1: "First t(59) 5 0.66, then t(59) = 0.66, then again t(59) = 0.66."}
    locator = SpanLocator(texts, shared=False)
    row = SimpleNamespace(text_id=1, lhs="t", df="59", comp="=", rhs="0.66", repaired=True)

    spans = [equation_span(locator, row) for _ in range(4)]

    assert [texts[1][a:b] for a, b in spans[:3]] == ["t(59) = 0.66", "t(59) = 0.66", "t(59) 5 0.66"]
    assert spans[3] is None  # three places, three rows
    assert len({*spans[:3]}) == 3


def test_a_row_not_read_from_repaired_text_is_not_located_in_it():
    # An LLM's row "t(59) = 0.66" for the printed "t(59) 5 0.66" is not at
    # the place the regex passes would have repaired it to: nothing says so.
    texts = {1: "It held, t(59) 5 0.66, p , .01."}
    locator = SpanLocator(texts, shared=False)

    def eq(lhs, df, comp, rhs, **attributes):
        return SimpleNamespace(text_id=1, lhs=lhs, df=df, comp=comp, rhs=rhs, **attributes)

    assert equation_span(locator, eq("t", "59", "=", "0.66")) is None
    assert equation_span(locator, eq("p", "", "<", ".01", repaired=False)) is None
    assert equation_span(locator, eq("t", "59", "=", "0.66", repaired=True)) == (9, 21)


def test_a_glitch_across_a_line_break_is_located_where_it_is_printed():
    # The passes read "\r\n" as one character; the span is that of the text exported
    texts = {1: "It held, t(59)\r\n5 0.66, p ,\r\n.01, and r\r5 .30."}
    locator = SpanLocator(texts, shared=False)

    def printed(lhs, df, comp, rhs):
        row = SimpleNamespace(text_id=1, lhs=lhs, df=df, comp=comp, rhs=rhs, repaired=True)
        span = equation_span(locator, row)
        return None if span is None else texts[1][span[0] : span[1]]

    assert printed("t", "59", "=", "0.66") == "t(59)\r\n5 0.66"
    assert printed("p", "", "<", ".01") == "p ,\r\n.01"
    assert printed("r", "", "=", ".30") == "r\r5 .30"


def test_an_expression_that_is_not_in_the_repaired_text_either_stays_null():
    texts = {1: "It held, t(59) 5 0.66, p , .01."}
    locator = SpanLocator(texts, shared=False)

    def eq(lhs, df, comp, rhs):
        return SimpleNamespace(text_id=1, lhs=lhs, df=df, comp=comp, rhs=rhs, repaired=True)

    assert equation_span(locator, eq("t", "59", "=", "0.67")) is None
    assert equation_span(locator, eq("p", "", "<", ".02")) is None
    assert equation_span(locator, eq("t", "59", "=", "0.66")) == (9, 21)
    assert equation_span(SpanLocator({}, shared=False), eq("t", "59", "=", "0.66")) is None


def test_export_emits_spans_and_fills_eq_verbatim(demo_paper):
    from bibr.export.json_export import _export_paper_payload

    sentence = demo_paper.contents.sentences[1]
    sentence.text = "It replicated prior work [1], t(28) = 3.42, see Table 1 and data."
    payload = _export_paper_payload(demo_paper)
    text = payload["text"][1]["text"]

    by_type = {x["xref_type"]: x for x in payload["xref"]}
    assert text[by_type["bib"]["start"] : by_type["bib"]["end"]] == "[1]"
    assert text[by_type["table"]["start"] : by_type["table"]["end"]] == "Table 1"
    url = payload["url"][0]
    assert text[url["start"] : url["end"]] == "data"
    eq = payload["stat"][0]
    assert eq["verbatim"] == "t(28) = 3.42" == text[eq["start"] : eq["end"]]


def test_export_gives_the_printed_span_of_an_expression_read_through_a_glitch(demo_paper):
    from bibr.export.json_export import _export_paper_payload

    demo_paper.contents.sentences[1].text = "It replicated prior work, t(28) 5 3.42, see Table 1."
    for equation in demo_paper.contents.equations:
        equation.repaired = True
    payload = _export_paper_payload(demo_paper)
    text = payload["text"][1]["text"]

    eq = payload["stat"][0]
    assert (eq["lhs"], eq["df"], eq["comp"], eq["rhs"]) == ("t", "28", "=", "3.42")
    assert eq["verbatim"] == "t(28) 5 3.42" == text[eq["start"] : eq["end"]]

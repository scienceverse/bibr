"""Scores against the publisher's XML, on small made-up papers."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from bibr.input.xml_entities import parse_xml
from evaluation import jats_metrics
from evaluation.jats_metrics import (
    Answers,
    is_p_column,
    read_key,
    read_prediction,
    score,
    table_number,
)
from evaluation.jats_statements import holds, holds_little_else, names_statement, under_heading
from evaluation.jats_text import (
    heading_key,
    norm,
    numbers,
    p_values,
    statistics,
    tex,
    text,
)


def article(body: str = "", back: str = "", front: str = "") -> bytes:
    return f"""<article xmlns:mml="http://www.w3.org/1998/Math/MathML">
      <front><article-meta>{front}</article-meta></front>
      <body>{body}</body><back>{back}</back></article>""".encode()


def key(page: str = "", **parts: str) -> Answers:
    return read_key(parse_xml(article(**parts)), page)


def export(*texts: str, **more) -> dict:
    """An export with one section for each "heading: text", or loose text."""
    sections, rows = [], []
    for i, s in enumerate(texts, 1):
        heading, _, content = s.partition(":: ")
        if content:
            sections.append({"section_id": i, "header": heading, "section_type": "unknown"})
        rows.append({"text_id": i, "text": content or s, "section_id": i if content else None})
    return {"text": rows, "section": sections, "metadata": {}, **more}


def scores(asked: Answers, given: dict) -> dict[str, list[int]]:
    return score(asked, read_prediction(given, None, asked))


# ---------------------------------------------------------------------------
# Text, p-values, statistics, numbers
# ---------------------------------------------------------------------------


def test_text_keeps_raised_numbers_apart_and_reads_a_formula_once():
    p = parse_xml(
        b"""<p>In 2024<sup>32</sup> x<sup>2</sup> + <alternatives><tex-math>$x$</tex-math>
        <math><mi>y</mi></math></alternatives><!-- note --></p>"""
    )
    assert text(p) == "In 2024 32 x2 + y"
    assert tex(r"$\mathrm{p}\,{\textless}\,.001$") == "p < .001"


def test_a_raised_minus_is_kept_and_a_flat_one_is_not_made_up():
    assert norm("p < 10⁻⁴") == "p < 10^-4"
    assert norm("p < 10-4") == "p < 10-4"


@pytest.mark.parametrize(
    ("printed", "value", "readable"),
    [
        ("p < 10⁻¹⁰", 1e-10, True),
        ("p < 10^-10", 1e-10, True),
        ("P = 3 × 10⁻⁴", 3e-4, True),
        ("p = 1.2e-05", 1.2e-5, True),
        ("p < 10-10", 1e-10, False),
        ("p < 10 −10", 1e-10, False),
        ("P = 3 × 10−4", 3e-4, False),
    ],
)
def test_powers_of_ten(printed, value, readable):
    plain, powers = p_values(printed)
    assert not plain
    ((_, found, can_be_read),) = powers
    assert found == pytest.approx(value)
    assert can_be_read is readable


def test_p_values_without_a_power():
    plain, powers = p_values("p = .032, P < 0.001 and p-value = 0.5; 95% CI, pH = 7; η²p = .02")
    assert plain == Counter({("=", 0.032): 1, ("<", 0.001): 1, ("=", 0.5): 1})
    assert not powers


def test_statistics_need_their_degrees_of_freedom_in_brackets():
    assert statistics("t(23) = 2.45, F(1, 97)=3.9 and χ²(2, N = 100) = 8.1") == Counter(
        {
            ("t", 23.0, None, "=", 2.45): 1,
            ("F", 1.0, 97.0, "=", 3.9): 1,
            ("chi2", 2.0, 100.0, "=", 8.1): 1,
        }
    )
    assert not statistics("t23 = 2.45")


def test_numbers_of_a_cell():
    assert numbers("−0.12 (0.03)") == [-0.12, 0.03]
    assert numbers("2–7") == [2.0, 7.0]
    assert numbers("16 −7.8") == [16.0, -7.8]
    assert numbers("1,136 (52.8)") == [1136.0, 52.8]
    assert numbers("PM10") == []


def test_heading_without_its_number():
    assert heading_key("2.1 Methods") == heading_key("II. Methods") == heading_key("METHODS")
    assert heading_key("[3H]Ryanodine binding") == "3hryanodinebinding"


# ---------------------------------------------------------------------------
# Rules of the scores
# ---------------------------------------------------------------------------


def test_a_power_that_lost_its_raised_sign_is_wrong_and_counts_once():
    asked = key(body="<p>We found p &lt; 10<sup>−10</sup> and p = .03.</p>")
    right = scores(asked, export("We found p < 10⁻¹⁰ and p = .03."))
    assert (right["p_power"], right["p_text"]) == ([1, 1, 1, 1], [1, 1, 1, 1])
    flat = scores(asked, export("We found p < 10-10 and p = .03."))
    assert (flat["p_power"], flat["p_text"]) == ([0, 1, 1, 0], [1, 1, 1, 1])
    lost = scores(asked, export("We found p = .03."))
    assert lost["p_power"] == [0, 0, 1, 0]


def test_powers_in_a_p_column_of_a_table_leave_the_measure_for_p_columns():
    body = """<table-wrap><label>Table 1</label><table>
      <thead><tr><th>Gene</th><th>p</th></tr></thead>
      <tbody><tr><td>A</td><td>2 × 10<sup>−6</sup></td></tr><tr><td>B</td><td>0.04</td></tr></tbody>
      </table></table-wrap>"""
    asked = key(body=body)
    html = (
        "<table><thead><tr><th>Gene</th><th>p</th></tr></thead><tbody><tr><td>A</td>"
        "<td>2 × 10{}</td></tr><tr><td>B</td><td>0.04</td></tr></tbody></table>"
    )
    for readable in ("⁻⁶", "^-6", "<sup>−6</sup>", "<sup>−</sup> <sup>6</sup>"):
        good = scores(asked, export(table=[{"label": "Table 1", "html": html.format(readable)}]))
        assert (good["p_power"], good["tab_p"]) == ([1, 1, 1, 1], [1, 1, 1, 1]), readable
        assert good["cell_named"] == [2, 2, 2, 2], readable
    flat = scores(asked, export(table=[{"label": "Table 1", "html": html.format("-6")}]))
    assert (flat["p_power"], flat["tab_p"]) == ([0, 1, 1, 0], [1, 1, 1, 1])


@pytest.mark.parametrize(
    "xml",
    [
        "t<sub>31</sub> = 20.20",
        "<mml:math><mml:msub><mml:mi>t</mml:mi><mml:mn>31</mml:mn></mml:msub></mml:math> = 20.20",
    ],
)
def test_degrees_of_freedom_as_a_subscript_in_the_xml(xml):
    printed = export("A test, t(31) = 20.20, was run.")
    # The page prints brackets: the value is asked for.
    asked = key("A test, t(31) = 20.20, was run.", body=f"<p>A test, {xml}, was run.</p>")
    assert scores(asked, printed)["stat_text"] == [1, 1, 1, 1]
    assert scores(asked, export("A test was run."))["stat_text"] == [0, 0, 1, 0]
    # The page prints a subscript: neither asked for nor wrong.
    asked = key("A test, t31 = 20.20, was run.", body=f"<p>A test, {xml}, was run.</p>")
    assert scores(asked, export("A test, t31 = 20.20, was run."))["stat_text"] == [0, 0, 0, 0]
    assert scores(asked, printed)["stat_text"] == [0, 0, 0, 0]


def test_other_subscripts_are_left_alone():
    asked = key(
        "x", body="<p>CO<sub>2</sub> = 4.1, IC<sub>50</sub> = 3.2, set<sub>31</sub> = 2</p>"
    )
    assert not asked.statistics
    assert not asked.statistics_free


COI = "The authors declare that they have no competing interests in this made-up study."
METHODS = (
    "Sixty people took part in the first of two made-up experiments. Each sat before a screen in a "
    "quiet room, read twelve invented words aloud, and pressed the left key for a noun or the right "
    "key for a verb. Between the blocks they rested for five minutes with their eyes closed. A bell "
    "marked the end of every pause. Those who had slept badly were invited again on another day, "
    "because tired readers respond more slowly. We left out trials below a quarter of a second."
)
ETHICS = "The study was approved by the ethics committee of Placeholder University (no. 12/2026)."


def test_a_statement_under_its_heading_counts_although_the_field_holds_more():
    asked = key(back=f"<sec><title>Ethics approval</title><p>{ETHICS}</p></sec>")
    given = export(
        f"Ethics approval:: {ETHICS}", metadata={"ethics_statement": f"{METHODS} {ETHICS}"}
    )
    out = scores(asked, given)
    assert (out["st_ethics"], out["stf_ethics"]) == ([1, 1, 1, 1], [0, 1, 1, 0])
    given["metadata"]["ethics_statement"] = "Ethics. " + ETHICS
    assert scores(asked, given)["stf_ethics"] == [1, 1, 1, 1]
    # Under another heading and without a field, the statement is not found.
    assert scores(asked, export(f"Participants:: {ETHICS}"))["st_ethics"] == [0, 0, 1, 0]


def test_the_heading_is_read_before_the_type_of_the_section():
    asked = key(back=f"<sec><title>Competing interests</title><p>{COI}</p></sec>")
    given = export("Use of AI:: No tools were used for this work.", f"Competing interests:: {COI}")
    given["section"][0]["section_type"] = "coi"
    assert scores(asked, given)["st_coi"] == [1, 1, 1, 1]
    # Without a fitting heading, the section with the type is read.
    given = export(f"Declarations:: {COI}")
    given["section"][0]["section_type"] = "coi"
    assert scores(asked, given)["st_coi"] == [1, 1, 1, 1]


def test_a_heading_that_a_reader_takes_for_text_still_has_its_statement():
    asked = key(back=f"<sec><title>Ethics approval</title><p>{ETHICS}</p></sec>")
    # In one paragraph, in the middle of a paragraph, in a paragraph of its own, and with spaces inside
    # the words.
    for given in (
        export(f"Declarations:: Ethics approval {ETHICS}"),
        export(f"Declarations:: {COI} Ethics approval: {ETHICS}"),
        export("Ethics approval", ETHICS),
        export(f"E TH I C S A PP ROVAL:: {ETHICS}"),
        export(f"{COI} E TH I C S A PP ROVAL {ETHICS}"),
    ):
        assert scores(asked, given)["st_ethics"] == [1, 1, 1, 1]
    # Two paragraphs further down, the text no longer belongs to the heading.
    assert scores(asked, export("Ethics approval", METHODS, ETHICS))["st_ethics"] == [0, 0, 1, 0]
    # The XML has no heading: nothing is made up from the text.
    asked = key(back=f'<sec sec-type="ethics"><p>{ETHICS}</p></sec>')
    assert scores(asked, export(METHODS, ETHICS))["st_ethics"] == [0, 0, 1, 0]


def test_a_word_of_the_statement_is_not_taken_for_its_heading():
    text = "Open Access funding enabled and organized by Placeholder. A made-up foundation paid the rest."
    asked = key(back=f"<sec><title>Funding</title><p>{text}</p></sec>")
    assert scores(asked, export(f"Thanks:: We thank all. {text}"))["st_funding"] == [0, 0, 1, 0]
    given = export(f"Thanks:: We thank all. Funding {text}")
    assert scores(asked, given)["st_funding"] == [1, 1, 1, 1]


@pytest.mark.parametrize(
    ("kind", "heading"),
    [
        ("coi", "Conflicts of Interest"),
        ("coi", "Conficts of interest"),  # the font lost a ligature
        ("coi", "8. Declaration of competing interest"),
        ("data_availability", "Availability of data and materials"),
        ("data_availability", "Code availability"),
        ("funding", "Funding information"),
        ("ethics", "Ethics approval and consent to participate"),
        ("acknowledgment", "Acknowledgements"),
        ("author_contributions", "CRediT authorship contribution statement"),
    ],
)
def test_headings_that_name_a_statement(kind, heading):
    assert names_statement(kind, heading)


@pytest.mark.parametrize(
    ("kind", "heading"),
    [
        ("coi", "Generative AI statement"),
        ("coi", "Publisher's note"),
        ("coi", "Disclosure"),
        ("funding", "Data availability"),
        ("ethics", None),
        ("unknown", "Funding"),
    ],
)
def test_headings_that_do_not(kind, heading):
    assert not names_statement(kind, heading)


def test_disclosure_counts_only_without_a_clearer_heading():
    assert under_heading("coi", ["Methods", "Disclosure"]) == [1]
    assert under_heading("coi", ["Disclosure", "Conflict of interest"]) == [1]


def test_a_short_statement_must_stand_there_word_for_word():
    assert holds(["Not applicable."], ["Ethics approval Not applicable."])
    assert not holds(["Not applicable."], ["The rule is applicable to all of them."])
    assert holds(["None."], ["Funding: none"])
    assert not holds(["None."], ["Nonetheless, it was funded."])


def test_a_long_statement_may_lose_letters_but_not_its_half():
    assert holds([COI], [COI.replace("st", "t")])
    assert not holds([COI], [COI[: len(COI) // 3]])


def test_a_field_holds_little_else_when_most_of_it_is_the_statement():
    assert holds_little_else([COI], ["Competing interests. " + COI])
    assert holds_little_else(["None declared."], ["Conflict of interest: None declared. " + ETHICS])
    assert not holds_little_else(["None declared."], [f"{COI} {ETHICS} None declared."])
    assert not holds_little_else([COI], [f"{METHODS} {COI} {ETHICS}"])
    # A little less other text than statement passes, twice as much does not.
    assert holds_little_else([METHODS[: len(METHODS) * 3 // 5]], [METHODS])
    assert not holds_little_else([METHODS[: len(METHODS) // 3]], [METHODS])


def test_tables_and_their_numbers():
    assert table_number("Table 2. Results") == "2"
    assert table_number("TABLE IV") == "IV"
    assert table_number("Table A.1") == "A1"
    assert is_p_column("p value (two-sided)")
    assert is_p_column("Holm-adjusted P")
    assert not is_p_column("F, p")


def test_a_repeated_header_further_down_does_not_make_the_header_longer():
    row = "<tr><td>{}</td><td>{}</td></tr>"
    top = "<thead><tr><th>Item</th><th>N</th></tr></thead>"
    html = f"<table>{top}<tbody>{row.format('A', 1)}</tbody>{top}<tbody>{row.format('B', 2)}</tbody></table>"
    given = read_prediction(export(table=[{"label": "Table 1", "html": html}]), None, Answers())
    assert given.tables[0].grids[0].head == 1
    assert given.numbers.plain == Counter([1.0, 2.0])


def test_headerless_continuation_table_matches_one_piece_across_all_jats_table_metrics():
    body = """<table-wrap><label>Table 1</label><table>
      <thead><tr><th>Var</th><th>p</th></tr></thead>
      <tbody><tr><td>A</td><td>0.01</td></tr><tr><td>B</td><td>0.02</td></tr></tbody>
      </table></table-wrap>"""
    asked = key(body=body)

    one_piece_html = (
        "<table><thead><tr><th>Var</th><th>p</th></tr></thead>"
        "<tbody><tr><td>A</td><td>0.01</td></tr><tr><td>B</td><td>0.02</td></tr></tbody></table>"
    )
    two_piece_headerless_html = (
        "<table><thead><tr><th>Var</th><th>p</th></tr></thead>"
        "<tbody><tr><td>A</td><td>0.01</td></tr></tbody></table>\n"
        "<table><tbody><tr><td>B</td><td>0.02</td></tr></tbody></table>"
    )
    two_piece_repeated_hdr_html = (
        "<table><thead><tr><th>Var</th><th>p</th></tr></thead>"
        "<tbody><tr><td>A</td><td>0.01</td></tr></tbody></table>\n"
        "<table><thead><tr><th>Var</th><th>p</th></tr></thead>"
        "<tbody><tr><td>B</td><td>0.02</td></tr></tbody></table>"
    )

    sc_one = scores(
        asked, export(table=[{"label": "Table 1", "header_rows": 1, "html": one_piece_html}])
    )
    sc_hl_joined = scores(
        asked,
        export(table=[{"label": "Table 1", "header_rows": 1, "html": two_piece_headerless_html}]),
    )
    sc_rep_joined = scores(
        asked,
        export(table=[{"label": "Table 1", "header_rows": 1, "html": two_piece_repeated_hdr_html}]),
    )
    # Also test two separate table[] export entries (piece 1 headed, piece 2 headerless)
    sc_two_entries = scores(
        asked,
        export(
            table=[
                {
                    "label": "Table 1",
                    "header_rows": 1,
                    "html": "<table><thead><tr><th>Var</th><th>p</th></tr></thead>"
                    "<tbody><tr><td>A</td><td>0.01</td></tr></tbody></table>",
                },
                {
                    "label": "Table 1",
                    "header_rows": 0,
                    "html": "<table><tbody><tr><td>B</td><td>0.02</td></tr></tbody></table>",
                },
            ]
        ),
    )

    for variant in (sc_one, sc_hl_joined, sc_rep_joined, sc_two_entries):
        assert variant["tab_num"] == [2, 2, 2, 2]
        assert variant["tab_val"] == [2, 2, 2, 2]
        assert variant["tab_p"] == [2, 2, 2, 2]
        assert variant["tab_head"] == [1, 1, 1, 1]
        assert variant["cell_place"] == [2, 2, 2, 2]
        assert variant["cell_named"] == [2, 2, 2, 2]


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(jats_metrics, "pdf_text", lambda _path: "")
    for paper in ("a", "b"):
        (tmp_path / "raw" / paper).mkdir(parents=True)
        (tmp_path / "raw" / paper / "jats.xml").write_bytes(article(body="<p>With p = .03.</p>"))
    (tmp_path / "pred").mkdir()
    (tmp_path / "pred" / "a.json").write_text(json.dumps(export("With p = .03.")), encoding="utf-8")
    out = tmp_path / "scores.json"
    argv = [str(tmp_path / "raw"), str(tmp_path / "pred"), str(out), "--show", "p_text"]
    assert jats_metrics.main(argv) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    # Paper b has no prediction. It counts with nothing found.
    assert report["missing"] == ["b"]
    summary = report["summary"]["p_text"]
    assert (summary["recall"], summary["precision"]) == (0.5, 1.0)
    assert (summary["papers"], summary["without_mistake"]) == (2, 1)
    assert "b: lost ('=', 0.03)" in capsys.readouterr().out

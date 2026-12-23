"""Structural XML links retain their identities through segmentation and v13 export."""

import pytest

from bibr.clients.skipped import SkippedLlmClient
from bibr.config import snapshot_settings
from bibr.export.json_export import export_paper_to_json
from bibr.export.models import PaperExport
from bibr.input.file import InputFile, InputFormat
from bibr.input.jats_native import JatsParser
from bibr.paper import Paper
from bibr.paper_contents import PaperSection
from bibr.pipeline.stages.post_parse import post_parse


def _parse(body, *, back="", segments=None):
    xml = f"<article><body>{body}</body><back>{back}</back></article>"
    parser = JatsParser(xml.encode())
    contents = parser.parse()
    if segments is None:
        segments = [[text] for text in parser.assembler.segmentable_texts]
    parser.apply_segmentation(contents, segments)
    parser.create_content_sections(contents)
    return contents


def _export(contents):
    source = InputFile("example.xml", input_format=InputFormat(".xml", "", "xml"))
    paper = Paper(source, contents=contents, metadata=contents.preparsed_metadata)
    return PaperExport.model_validate(export_paper_to_json(paper))


async def test_display_formula_has_one_row_and_surrounding_links_keep_their_text():
    contents = _parse(
        """<sec id="intro"><title>Introduction</title>
          <p>Inline <inline-formula><tex-math>z=x</tex-math></inline-formula> stays.
          See <xref ref-type="sec" rid="s2">Methods</xref> and
          <xref ref-type="disp-formula" rid="e2">Eq. (1)</xref>.</p>
        </sec>
        <sec id="s2"><label>2</label><title>Methods</title>
          <p>We assume:
          <disp-formula id="e2"><label>(1)</label><tex-math>$$c=d$$</tex-math></disp-formula>
          Use <xref rid="e2">this relation</xref> and <ext-link href="https://example.org/a">code</ext-link>.</p>
        </sec>""",
        segments=[
            ["Inline z=x stays.", "See Methods and Eq. (1)."],
            ["We assume:"],
            ["Use this relation and code."],
        ],
    )
    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False  # Controls statistical extraction.
    paper = await post_parse(
        contents, "example.xml", "example", llm_client=SkippedLlmClient(), settings=settings
    )
    doc = PaperExport.model_validate(export_paper_to_json(paper, include_diagnostics=True))
    assert [(s.text_id, s.text) for s in doc.text] == [
        (1, "Inline z=x stays."),
        (2, "See Methods and Eq. (1)."),
        (3, "We assume:"),
        (4, "Use this relation and code."),
    ]
    (eq,) = doc.equation
    assert (eq.equation_id, eq.latex, eq.label, eq.text_id) == (1, "c=d", "1", None)
    assert (eq.section_id, eq.paragraph_id) == (2, 3)
    assert [s.paragraph_id for s in doc.text] == [1, 1, 2, 4]
    assert [(x.text_id, x.xref_type, x.target_id) for x in doc.xref] == [
        (2, "section", 2),
        (2, "equation", 1),
        (4, "equation", 1),
    ]
    for x in doc.xref:
        assert doc.text[x.text_id - 1].text[x.start : x.end] == x.contents
    (link,) = doc.url
    assert (link.text_id, link.link_text) == (4, "code")
    assert doc.text[3].text[link.start : link.end] == "code"


def test_named_and_misnumbered_links_survive_section_reordering():
    contents = _parse(
        """<sec id="first"><title>1. Intro</title>
          <p>Start here.</p>
          <p>See <xref ref-type="sec" rid="methods">Section 1</xref>.</p>
          <sec id="methods"><title>Methods</title>
            <disp-formula id="main"><tex-math>x=y</tex-math></disp-formula>
          </sec>
        </sec>""",
        back="""<app-group><app id="appendix"><title>Proof</title>
          <p>Recall <xref rid="methods">Methods</xref> and <xref rid="main">the model</xref>.</p>
        </app></app-group>""",
    )
    # A post-parse stage can append a section whose text precedes all existing rows.
    contents.sections.append(PaperSection(45, "Summary", 1, 0))
    contents.sentences[0].section_id = 45
    doc = _export(contents)
    assert [s.header for s in doc.section] == ["Summary", "1. Intro", "Methods", "Proof"]
    assert doc.equation[0].section_id == 3
    assert [(x.contents, x.target_id) for x in doc.xref] == [
        ("Section 1", 3),
        ("Methods", 3),
        ("the model", 1),
    ]


@pytest.mark.parametrize("rid", ["missing", "ambiguous", "unreadable"])
def test_explicit_unresolved_id_never_retargets_to_a_matching_number(rid):
    doc = _export(
        _parse(
            f"""<sec id="ambiguous"><label>4</label><title>Methods</title>
          <p>See <xref ref-type="sec" rid="{rid}">Section 4</xref> and
          <xref ref-type="disp-formula" rid="{rid}">Eq. (1)</xref>.</p>
          <disp-formula><label>(1)</label>x=y</disp-formula>
          <disp-formula id="unreadable"><label>(2)</label><graphic href="eq.png"/></disp-formula>
        </sec>
        <sec id="ambiguous"><title>Results</title></sec>"""
        )
    )
    assert [eq.latex for eq in doc.equation] == ["x=y"]
    assert [(x.xref_type, x.target_id) for x in doc.xref] == [("section", None), ("equation", None)]


def test_unanchored_numbers_use_separate_labels_and_refuse_restarted_numbering():
    doc = _export(
        _parse(
            """<sec><label>4.1</label><title>Methods</title>
          <p>See <xref ref-type="sec">Section 4.1</xref> and <xref ref-type="formula">Eq. (2a)</xref>.</p>
          <disp-formula-group>
            <disp-formula id="a">a=b<label>(2a)</label></disp-formula>
            <disp-formula id="b"><label>(1)</label>x=y</disp-formula>
            <disp-formula id="c"><label>(1)</label>y=z</disp-formula>
          </disp-formula-group>
          <p>Compare <xref ref-type="disp-formula" rid="c b">these equations</xref>
          with <xref ref-type="disp-formula">Eq. (1)</xref>.</p>
        </sec>"""
        )
    )
    assert doc.section[0].header == "Methods"
    assert [(eq.label, eq.latex) for eq in doc.equation] == [
        ("2a", "a=b"),
        ("1", "x=y"),
        ("1", "y=z"),
    ]
    assert [(x.contents, x.target_id) for x in doc.xref] == [
        ("Section 4.1", 1),
        ("Eq. (2a)", 1),
        ("these equations", 3),
        ("these equations", 2),
        ("Eq. (1)", None),
    ]


def test_formula_at_entry_zero_and_links_in_captions_and_notes():
    doc = _export(
        _parse(
            """<disp-formula id="first">x=y</disp-formula>
        <supplementary-material id="data"><label>Dataset</label></supplementary-material>
        <fig><caption><p>See <xref rid="first">the model</xref> and
          <xref ref-type="table" rid="data">raw data</xref>.</p></caption></fig>""",
            back="""<fn-group><fn><p>In <xref ref-type="app" rid="proof">our proof</xref>
          see <xref rid="data">the data</xref>.</p></fn></fn-group>
        <app-group><app id="proof"><title>Proof</title><p>Derivation.</p></app></app-group>""",
        )
    )
    assert [(doc.text[x.text_id - 1].kind, x.xref_type, x.target_id) for x in doc.xref] == [
        ("caption", "equation", 1),
        ("caption", "supplement", 1),
        ("footnote", "section", 1),
        ("footnote", "supplement", 1),
    ]
    assert doc.footnote[0].text_id == doc.xref[-1].text_id
    assert doc.figure[0].text_id == doc.xref[0].text_id


def test_display_math_keeps_one_representation_and_omits_metadata():
    doc = _export(
        _parse(r"""
        <disp-formula><object-id>10.1234/eq</object-id><label>(2)</label>
          <tex-math>c=d</tex-math></disp-formula>
        <disp-formula><math><semantics><mrow><mi>x</mi><mn>2</mn></mrow>
          <annotation encoding="application/x-tex">x^2</annotation>
        </semantics></math></disp-formula>
        <disp-formula><math><semantics><mi>y</mi>
          <annotation-xml><ci>y</ci></annotation-xml>
        </semantics></math></disp-formula>
    """)
    )
    assert [eq.latex for eq in doc.equation] == ["c=d", "x^2", "y"]
    assert doc.text == []


def test_unanchored_equation_lists_resolve_each_member_by_label():
    doc = _export(
        _parse("""
        <p>See Eqs. (1)–(3) and compare Eqs. (1) and (3).</p>
        <disp-formula><label>(3)</label>x=y</disp-formula>
        <disp-formula><label>(1)</label>y=z</disp-formula>
        <disp-formula><label>(2)</label>z=x</disp-formula>
    """)
    )
    assert [x.target_id for x in doc.xref] == [2, 3, 1, 2, 1]


@pytest.mark.parametrize(
    "mention",
    [
        "Eqs. (2.1) and (2.2)",
        '<xref ref-type="disp-formula">Eqs. (2.1) and (2.2)</xref>',
        'Eqs. <xref ref-type="disp-formula">(2.1) and (2.2)</xref>',
    ],
)
def test_equation_lists_keep_distinct_labels_with_the_same_major_number(mention):
    displays = "".join(
        f"<disp-formula><label>({label})</label>x=y</disp-formula>"
        for label in ("2", "2.1", "2.2", "2.3", "2a", "2b", "A.2")
    )
    doc = _export(
        _parse(
            f"<p>See {mention}, then Eqs. (2a) and (2b). "
            "Compare Eqs. (2.1)–(2.3) with Eqs. (A.2) and (B.2).</p>" + displays
        )
    )
    assert [x.target_id for x in doc.xref] == [2, 3, 5, 6, 2, 3, 4, 7, None]
    for x in doc.xref:
        assert doc.text[x.text_id - 1].text[x.start : x.end] == x.contents


def test_specific_labels_do_not_fall_back_to_their_first_integer():
    doc = _export(
        _parse("""
        <sec><title>2. Theory</title>
          <p>See <xref ref-type="sec">Section 2.1</xref> and
          <xref ref-type="disp-formula">Eq. (2a)</xref>, then Eq. (2.3).</p>
          <disp-formula><label>(2)</label>x=y</disp-formula>
          <disp-formula><label>(2.3)</label>y=z</disp-formula>
        </sec>
    """)
    )
    assert [x.target_id for x in doc.xref] == [None, None, 2]


def test_untyped_missing_ids_do_not_capture_numbers_elsewhere_in_the_same_sentence():
    doc = _export(
        _parse("""
        <sec><title>1. Intro</title>
          <p>See <xref rid="missing1">Section 1</xref> and <xref rid="missing2">Eq. (2)</xref>.
          Then see Section 1 and Eq. (2).</p>
          <disp-formula><label>(2)</label>y=z</disp-formula>
        </sec>
    """)
    )
    for kind in ("equation", "section"):
        assert [x.target_id for x in doc.xref if x.xref_type == kind] == [None, 1]


def test_mixed_formula_keeps_the_whole_expression():
    doc = _export(
        _parse("""
        <disp-formula>y=<math><semantics><mi>x</mi>
          <annotation encoding="application/x-tex">x</annotation>
        </semantics></math>+1</disp-formula>""")
    )
    # Pretty-printed whitespace can survive the boundary between math and prose.
    assert [eq.latex.replace(" ", "") for eq in doc.equation] == ["y=x+1"]


def test_long_numeric_anchor_does_not_interrupt_structural_linking():
    number = "9" * 5000
    doc = _export(
        _parse(f"""
        <p>See <xref ref-type="sec" rid="s1">Section {number}</xref>
        and <xref ref-type="disp-formula" rid="e1">Eq. ({number})</xref>.</p>
        <sec id="s1"><title>Theory</title><disp-formula id="e1">y=z</disp-formula></sec>
    """)
    )
    assert [(x.xref_type, x.target_id) for x in doc.xref] == [("section", 1), ("equation", 1)]

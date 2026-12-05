"""Tests for bibr.input.jats_declared: what a JATS article declares beyond its
text, and its export to the schema 12.6 keys."""

from pathlib import Path

from bibr.export.json_export import export_paper_to_json
from bibr.export.models import OMITTABLE_ROOT_KEYS
from bibr.input.file import InputFile, InputFormat
from bibr.input.jats_declared import read_declared
from bibr.input.jats_native import JatsParser
from bibr.input.xml_entities import parse_xml
from bibr.paper import Paper
from bibr.paper_contents import CanonicalSection, PaperContents, PaperSection, PaperSentence

DECLARING_JATS = b"""<?xml version="1.0"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink" article-type="research-article">
  <front>
    <article-meta>
      <article-id pub-id-type="doi">10.1234/declared.2026</article-id>
      <article-categories>
        <subj-group subj-group-type="heading"><subject>Research Article</subject></subj-group>
        <subj-group subj-group-type="article-features">
          <compound-subject>
            <compound-subject-part content-type="code">open-data</compound-subject-part>
            <compound-subject-part content-type="label">Open Data</compound-subject-part>
          </compound-subject>
        </subj-group>
      </article-categories>
      <title-group><article-title>Declared things</article-title></title-group>
      <contrib-group>
        <contrib contrib-type="author">
          <name><surname>Smith</surname><given-names>Anna</given-names></name>
          <role vocab="credit">Conceptualization</role>
          <xref ref-type="aff" rid="a1"/>
        </contrib>
        <contrib contrib-type="editor">
          <name><surname>Editor</surname><given-names>Eve</given-names></name>
          <role>Academic Editor</role>
        </contrib>
      </contrib-group>
      <aff id="a1"><label>1</label><institution-wrap>
        <institution-id institution-id-type="ror">https://ror.org/02c2kyt77</institution-id>
        <institution>Test University</institution></institution-wrap></aff>
      <history>
        <date date-type="received"><day>1</day><month>10</month><year>2025</year></date>
        <date date-type="accepted"><day>2</day><month>2</month><year>2026</year></date>
      </history>
      <related-article related-article-type="preprint" ext-link-type="doi"
        xlink:href="10.31234/osf.io/abcde"/>
      <permissions>
        <copyright-statement>2026 The Authors</copyright-statement>
        <copyright-year>2026</copyright-year>
        <copyright-holder>The Authors</copyright-holder>
      </permissions>
      <kwd-group><kwd>declared</kwd></kwd-group>
      <kwd-group kwd-group-type="research-organism"><kwd>Human</kwd></kwd-group>
      <funding-group>
        <award-group>
          <funding-source><institution-wrap>
            <institution-id institution-id-type="FundRef">http://dx.doi.org/10.13039/501100001659</institution-id>
            <institution>Test Foundation</institution></institution-wrap></funding-source>
          <award-id>TF-123</award-id>
          <principal-award-recipient><name><surname>Smith</surname><given-names>Anna</given-names></name>
          </principal-award-recipient>
        </award-group>
      </funding-group>
      <counts><word-count count="2500"/></counts>
    </article-meta>
  </front>
  <body>
    <boxed-text><caption><title>Statement of Relevance</title></caption>
      <p>This matters.</p></boxed-text>
    <sec><title>Results</title><p>The effect was there.</p>
      <fig id="f1"><label>Figure 1</label><caption><p>Means.</p></caption>
        <graphic xlink:href="f1.png"><alt-text>A bar chart.</alt-text></graphic></fig>
      <table-wrap id="t1"><label>Table 1</label><caption><p>Ages.</p></caption>
        <table><thead><tr><th rowspan="2">Group</th><th colspan="2">Age</th></tr>
          <tr><th>M</th><th>SD</th></tr></thead>
          <tbody><tr><td>Young</td><td>21</td><td>2</td></tr></tbody></table></table-wrap>
    </sec>
  </body>
  <back>
    <sec><title>Use of AI</title><p>No generative AI was used.</p></sec>
    <sec sec-type="supplementary-material"><title>Supporting information</title>
      <supplementary-material mimetype="text" mime-subtype="csv" xlink:href="s1.csv">
        <label>S1 Data</label><caption><p>Raw data.</p></caption>
        <object-id pub-id-type="doi">10.1234/declared.2026.s001</object-id>
      </supplementary-material></sec>
    <ref-list>
      <ref id="r1"><element-citation publication-type="data" specific-use="isSupplementedBy">
        <person-group person-group-type="author"><name><surname>Smith</surname></name></person-group>
        <data-title>The data</data-title><year>2026</year></element-citation></ref>
    </ref-list>
  </back>
  <sub-article article-type="aggregated-review-documents" specific-use="decision-letter" id="d0">
    <front-stub>
      <article-id pub-id-type="doi">10.1234/declared.2026.r002</article-id>
      <title-group><article-title>Decision Letter 0</article-title></title-group>
      <contrib-group><contrib contrib-type="editor">
        <name><surname>Editor</surname><given-names>Eve</given-names></name>
        <role>Academic Editor</role></contrib></contrib-group>
    </front-stub>
    <body><p>Please revise.</p>
      <fig id="rf1"><caption><p>A reviewer's figure.</p></caption></fig></body>
  </sub-article>
  <sub-article article-type="author-comment" id="a0">
    <front-stub><title-group><article-title>Author response to Decision Letter 0</article-title>
      </title-group></front-stub>
    <body><p>We revised.</p></body>
  </sub-article>
</article>"""


def _article():
    return parse_xml(DECLARING_JATS)


def test_metadata_and_statements():
    d = read_declared(_article())
    md = d.metadata
    assert md["article_type"] == "research-article"
    assert md["received_date"] == "2025-10-01"
    assert md["accepted_date"] == "2026-02-02"
    assert md["copyright_holder"] == "The Authors"
    assert md["copyright_year"] == 2026
    assert md["word_count"] == 2500
    assert md["significance_statement"] == "This matters."
    assert md["ai_statement"] == "No generative AI was used."
    assert "revised_date" not in md  # absent, so omitted


def test_subjects_related_and_contributors():
    d = read_declared(_article())
    assert [(s["scheme"], s["term"], s["code"]) for s in d.subjects] == [
        ("heading", "Research Article", None),
        ("open-science-badge", "Open Data", "open-data"),
        ("research-organism", "Human", None),
    ]
    assert d.related == [
        {"relation": "preprint", "doi": "10.31234/osf.io/abcde", "url": None, "title": None}
    ]
    # the article's editor and the decision letter's editor are one contributor
    assert len(d.contributors) == 1
    assert d.contributors[0]["family"] == "Editor"
    assert d.contributors[0]["role"] == ["Academic Editor"]


def test_reviews_keep_their_paragraphs_apart():
    d = read_declared(_article())
    assert [r["review_type"] for r in d.reviews] == ["decision_letter", "author_response"]
    assert d.reviews[0]["round"] == 1
    assert d.reviews[0]["doi"] == "10.1234/declared.2026.r002"
    assert d.reviews[0]["contributor_ids"] == [1]
    assert d.reviews[1]["contributor_ids"] == []  # by the paper's authors
    # a figure's caption is no paragraph of the review
    assert d.review_paragraphs == [["Please revise."], ["We revised."]]


def test_supplements_funding_ror_and_data_citations():
    d = read_declared(_article())
    assert d.supplements == [
        {
            "label": "S1 Data",
            "caption": "Raw data.",
            "doi": "10.1234/declared.2026.s001",
            "url": None,
            "file_name": "s1.csv",
            "media_type": "text/csv",
        }
    ]
    assert d.awards == [
        {
            "funder": "Test Foundation",
            "award_ids": ["TF-123"],
            "funder_doi": "10.13039/501100001659",
            "recipients": ["Anna Smith"],
        }
    ]
    assert d.affiliation_ror == {"Test University": "https://ror.org/02c2kyt77"}
    assert d.bib_relation == ["supplements"]


def test_parser_reads_alt_text_header_rows_and_roles():
    contents = JatsParser(DECLARING_JATS).parse()
    assert contents.declared is not None
    assert [f.alt_text for f in contents.figures] == ["A bar chart."]
    assert [f.image_file for f in contents.figures] == ["f1.png"]
    assert [t.header_rows for t in contents.tables] == [2]
    author = contents.preparsed_metadata.authors[0]
    assert author.role == ["Conceptualization"]
    # the ROR ID is not part of the affiliation's text
    assert author.affiliation == "Test University"


def _paper(contents: PaperContents, metadata) -> Paper:
    return Paper(
        input_file=InputFile(
            path=Path("/tmp/declared.xml"),
            file_hash="abc123",
            input_format=InputFormat(
                file_extension=".xml", detected_mime_type="application/xml", file_type="xml"
            ),
        ),
        metadata=metadata,
        contents=contents,
    )


def test_export_writes_the_12_6_keys():
    contents = JatsParser(DECLARING_JATS).parse()
    contents.sentences = [
        PaperSentence(text_id=1, text="The effect was there.", section_id=1, paragraph_id=1)
    ]
    metadata = contents.preparsed_metadata
    # the pipeline's reference stage takes the natively parsed references
    metadata.references = list(contents.native_references or [])
    payload = export_paper_to_json(_paper(contents, metadata), validate=False)
    assert payload["schema_version"] == "12.6"
    assert payload["metadata"]["article_type"] == "research-article"
    assert "open_practices_statement" not in payload["metadata"]  # the file has none
    assert [s["code"] for s in payload["subject"]] == [None, "open-data", None]
    assert [r["review_type"] for r in payload["review"]] == ["decision_letter", "author_response"]
    assert [r["text"] for r in payload["review_text"]] == ["Please revise.", "We revised."]
    assert payload["review_text"][1]["review_id"] == 2
    assert payload["funding"][0]["funder_doi"] == "10.13039/501100001659"
    assert payload["affiliation"][0]["ror"] == "https://ror.org/02c2kyt77"
    assert payload["author"][0]["credit_roles"] == [
        "https://credit.niso.org/contributor-roles/conceptualization/"
    ]
    assert payload["figure"][0]["alt_text"] == "A bar chart."
    assert payload["figure"][0]["image_file"] == "f1.png"
    assert payload["table"][0]["header_rows"] == 2
    assert [b.get("relation") for b in payload["bib"]] == ["supplements"]


def test_export_of_other_inputs_has_no_12_6_keys():
    contents = PaperContents(
        sentences=[PaperSentence(text_id=1, text="Hello.", section_id=1, paragraph_id=1)],
        sections=[
            PaperSection(section_id=0, header="Root", level=0, parent_section_id=None),
            PaperSection(
                section_id=1,
                header="Intro",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.INTRODUCTION,
            ),
        ],
        tables=[],
        links=[],
        sections_text={1: "Hello."},
    )
    from bibr.models import PaperMetadata

    payload = export_paper_to_json(
        _paper(contents, PaperMetadata(doi="10.1234/test", title="Test")), validate=False
    )
    assert not set(OMITTABLE_ROOT_KEYS) & set(payload)
    assert "article_type" not in payload["metadata"]
    assert payload["affiliation"] == []


def test_image_file_is_the_file_name_without_folder_or_query():
    from lxml import etree

    xlink = 'xmlns:xlink="http://www.w3.org/1999/xlink"'
    fig = etree.fromstring(
        f"<fig {xlink}><caption><p>A.</p></caption>"
        '<graphic xlink:href="images/pone.0001.g001.tif?v=2#x"/></fig>'
    )
    assert JatsParser._image_file(fig) == "pone.0001.g001.tif"
    assert JatsParser._image_file(etree.fromstring("<fig><caption/></fig>")) is None

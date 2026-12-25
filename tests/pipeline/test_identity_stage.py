from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

from bibr.config import Settings
from bibr.input.file import InputFile
from bibr.models import PaperMetadata
from bibr.paper import Paper
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
)
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.identity import ExpectedIdentity
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.state import FileState


def _paper(text: str, *, doi: str = "") -> Paper:
    contents = PaperContents(
        sentences=[PaperSentence(1, text, 1, 1, page_number=1)],
        sections=[
            PaperSection(0, "Root", 0, None, CanonicalSection.TITLE),
            PaperSection(1, "Title", 1, 0, CanonicalSection.TITLE),
        ],
        tables=[],
        links=[],
        sections_text={},
    )
    input_file = InputFile(path="paper.pdf")
    input_file.file_hash = "a" * 16
    return Paper(
        input_file=input_file,
        contents=contents,
        metadata=PaperMetadata(doi=doi, title="Paper"),
    )


def _ctx(state: FileState) -> PipelineContext:
    return PipelineContext(
        file_states=[state],
        progress=NullProgress(),
        resources=MagicMock(),
        config=RunConfig(no_llm=True),
        settings=Settings,
    )


async def test_identity_stage_blocks_source_hash_mismatch_without_setting_file_error():
    from bibr.pipeline.stages.identity import IdentityValidationStage

    expected = ExpectedIdentity(
        queue_record_id="record-1",
        expected_doi="10.1234/paper",
        source_sha256="b" * 64,
        doi_required=True,
    )
    state = FileState(
        path=Path("paper.pdf"),
        expected_identity=expected,
        content_sha256="a" * 64,
        paper=_paper("Article DOI: 10.1234/paper", doi="10.1234/paper"),
    )

    await IdentityValidationStage().run(_ctx(state))

    assert state.error is None
    assert state.doi_selection is not None
    assert state.paper is not None
    assert "VAL_SOURCE_INTEGRITY" in {issue.code for issue in state.paper.validation_issues}
    issue = next(i for i in state.paper.validation_issues if i.code == "VAL_SOURCE_INTEGRITY")
    assert issue.blocking is True


async def test_validate_stage_recomputes_full_hash_for_manifest_disk_input(tmp_path, monkeypatch):
    from bibr.pipeline.stages.validate import ValidateStage

    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF-1.4\ncurrent bytes")
    valid = MagicMock(is_valid=True, native_artifact=None)
    monkeypatch.setattr("bibr.input.validate.validate_input_file", lambda *_args, **_kw: valid)
    state = FileState(path=source, content_sha256="0" * 64)

    await ValidateStage().run(_ctx(state))

    assert state.content_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()


async def test_identity_stage_reports_mismatch_and_keeps_source_selected_identity():
    from bibr.pipeline.stages.identity import IdentityValidationStage

    expected = ExpectedIdentity(
        queue_record_id="record-1", expected_doi="10.1234/expected", doi_required=True
    )
    state = FileState(
        path=Path("paper.pdf"),
        expected_identity=expected,
        content_sha256="a" * 64,
        paper=_paper("Article DOI: 10.1234/visible", doi="10.1234/stale"),
    )

    await IdentityValidationStage().run(_ctx(state))

    assert state.error is None
    assert state.paper is not None and state.paper.metadata is not None
    assert state.paper.metadata.doi == "10.1234/visible"
    assert "VAL_EXPECTED_ID_MISMATCH" in {issue.code for issue in state.paper.validation_issues}


async def test_identity_stage_clears_unrepresented_metadata_doi_without_manifest():
    from bibr.pipeline.stages.identity import IdentityValidationStage

    state = FileState(
        path=Path("paper.pdf"),
        paper=_paper("A paper with no source-visible DOI", doi="10.1234/stale"),
    )

    await IdentityValidationStage().run(_ctx(state))

    assert state.doi_selection is not None
    assert state.doi_selection.selected is None
    assert state.paper is not None and state.paper.metadata is not None
    assert state.paper.metadata.doi == ""


async def test_damaged_pdf_link_keeps_selected_doi(monkeypatch, caplog):
    from bibr.pipeline.stages.identity import IdentityValidationStage
    from bibr.structure import pdf_anchors

    paper = _paper("doi:10.1234/selected")
    paper.contents.pdf_uri_links = [{"page": 1, "uri": "https://example.org"}]
    state = FileState(path=Path("paper.pdf"), paper=paper)
    match = MagicMock(side_effect=ValueError("broken link"))
    monkeypatch.setattr(pdf_anchors, "add_pdf_anchor_links", match)

    await IdentityValidationStage().run(_ctx(state))

    match.assert_called_once()
    assert "Could not match PDF link annotations" in caplog.text
    assert state.error is None
    assert paper.metadata.doi == "10.1234/selected"


async def test_identity_stage_exports_additive_expected_identity_and_candidate_receipt():
    from bibr.pipeline.stages.export import _build_extraction
    from bibr.pipeline.stages.identity import IdentityValidationStage

    doi = "10.1234/paper"
    expected = ExpectedIdentity(
        queue_record_id="record-1",
        expected_doi=doi,
        expected_doi_sha256=hashlib.sha256(doi.encode()).hexdigest(),
        source_sha256="a" * 64,
        doi_required=True,
    )
    state = FileState(
        path=Path("paper.pdf"),
        expected_identity=expected,
        content_sha256="a" * 64,
        paper=_paper(f"Article DOI: {doi}", doi=""),
    )
    ctx = _ctx(state)

    await IdentityValidationStage().run(ctx)
    state.paper.extraction = _build_extraction(ctx, state.paper, state)
    payload = state.paper.export_to_json()

    assert payload["schema_version"] == "13.0"
    assert payload["metadata"]["doi"] == doi
    identity = payload["extraction"]["identity"]
    assert identity["expected"]["queue_record_id"] == "record-1"
    receipt = identity["receipt"]
    assert receipt["selected"]["normalized"] == doi
    assert receipt["selected"]["selection_tier"] == 4
    assert receipt["candidates"]


def test_identity_stage_is_immediately_after_post_parse_in_local_and_serve_plans():
    from bibr.pipeline.plans import build_stage_plan

    for mode in ("local", "serve"):
        stages = build_stage_plan(mode=mode, stream_backhalf=False, enrichers=[])
        names = [stage.name for stage in stages]
        assert names[names.index("extract") + 1] == "identity"


async def test_streaming_backhalf_runs_identity_immediately_after_post_parse():
    from bibr.pipeline.stages.render_ocr import StreamingRenderOcrStage

    events = []

    class FakeStage:
        def __init__(self, name):
            self.name = name

        async def run(self, ctx):
            events.append(self.name)

    state = FileState(path=Path("paper.pdf"), pdf_bytes=b"%PDF")
    ctx = _ctx(state)
    stage = StreamingRenderOcrStage(
        parse=FakeStage("parse"),
        post_parse=FakeStage("extract"),
        identity=FakeStage("identity"),
        enrich=FakeStage("enrich"),
        export=FakeStage("export"),
        layout=FakeStage("layout"),
        native_text=FakeStage("native_text"),
        ocr=FakeStage("ocr"),
    )

    await stage._run_backhalf(ctx, [state], asyncio.Semaphore(1))

    assert events == ["parse", "extract", "identity", "enrich", "export"]


def _banner_pdf() -> bytes:
    from tests.extract.pdf_builder import Page, TextRun, build_pdf

    return build_pdf(
        [
            Page(
                runs=[
                    TextRun(72, 700, "A paper with no printed DOI in its text"),
                    TextRun(
                        580,
                        200,
                        "Example J: first published as 10.1234/banner.7 on 1 May 1999.",
                        size=7,
                        angle=90,
                    ),
                ]
            )
        ],
        info={"doi": "10.1234/banner.7"},
    )


def _banner_paper() -> Paper:
    from bibr.paper_contents import RegionSummary

    paper = _paper("A paper with no printed DOI in its text")
    assert paper.contents is not None
    paper.contents.region_summaries = [
        RegionSummary(page=1, index=0, label="text", bbox=(100.0, 100.0, 700.0, 150.0))
    ]
    return paper


async def test_identity_stage_reads_the_input_pdf_that_was_processed(tmp_path):
    from bibr.field_states import FieldScope
    from bibr.pipeline.stages.export import _build_extraction
    from bibr.pipeline.stages.identity import IdentityValidationStage

    pdf = _banner_pdf()
    source = tmp_path / "paper.pdf"
    source.write_bytes(pdf)
    paper = _banner_paper()
    paper.field_scope = FieldScope(no_llm=True)
    state = FileState(path=source, content_sha256=hashlib.sha256(pdf).hexdigest(), paper=paper)
    ctx = _ctx(state)

    await IdentityValidationStage().run(ctx)
    state.paper.extraction = _build_extraction(ctx, state.paper, state)
    payload = state.paper.export_to_json()

    assert state.error is None
    assert payload["metadata"]["doi"] == "10.1234/banner.7"
    assert payload["extraction"]["fields"]["doi"]["source"] == "text_layer"
    receipt = payload["extraction"]["identity"]["receipt"]
    assert receipt["selected"]["source_kind"] == "text_layer"
    assert receipt["selected"]["marker_kind"] == "first_published_as"
    assert [(c["source_kind"], c["rejection_reason"]) for c in receipt["candidates"]] == [
        ("text_layer", None),
        ("pdf_info", "agreement_only"),
    ]


async def test_identity_stage_never_reads_a_file_that_differs_from_the_processed_bytes(tmp_path):
    from bibr.pipeline.stages.identity import IdentityValidationStage

    source = tmp_path / "paper.pdf"
    source.write_bytes(_banner_pdf())
    state = FileState(path=source, content_sha256="0" * 64, paper=_banner_paper())

    await IdentityValidationStage().run(_ctx(state))

    assert state.paper is not None and state.paper.metadata is not None
    assert state.paper.metadata.doi == ""
    assert state.doi_selection is not None and state.doi_selection.candidates == ()


async def test_identity_stage_reads_an_upload_that_has_no_file():
    from bibr.pipeline.stages.identity import IdentityValidationStage

    state = FileState(path=Path("upload.pdf"), caller_bytes=_banner_pdf(), paper=_banner_paper())

    await IdentityValidationStage().run(_ctx(state))

    assert state.paper is not None and state.paper.metadata is not None
    assert state.paper.metadata.doi == "10.1234/banner.7"


async def test_process_file_keeps_upload_bytes_past_ocr_for_identity():
    from bibr.pipeline.pipeline import Pipeline

    pipeline = Pipeline(stages=[], resources=MagicMock(), config=RunConfig(), settings=Settings)
    seen = {}

    async def _chunk(file_states, progress=None, config=None):
        state = file_states[0]
        state.free_pre_ocr()
        seen["pdf_bytes"], seen["caller_bytes"] = state.pdf_bytes, state.caller_bytes
        state.result_json = {}

    with patch.object(pipeline, "process_chunk", side_effect=_chunk):
        await pipeline.process_file(Path("upload.pdf"), content=b"%PDF-1.4 upload")

    assert seen == {"pdf_bytes": None, "caller_bytes": b"%PDF-1.4 upload"}


async def test_an_unreadable_pdf_leaves_the_parsed_text_pool(monkeypatch):
    from bibr.pipeline.stages.identity import IdentityValidationStage

    def unreadable(*_args, **_kwargs):
        raise ValueError("Data format error")

    monkeypatch.setattr("bibr.pipeline.stages.identity.read_pdf_doi_evidence", unreadable)
    paper = _banner_paper()
    assert paper.contents is not None
    paper.contents.sentences[0].text = "DOI: 10.1234/printed.1"
    state = FileState(path=Path("upload.pdf"), caller_bytes=_banner_pdf(), paper=paper)

    await IdentityValidationStage().run(_ctx(state))

    assert state.error is None
    assert state.paper is not None and state.paper.metadata is not None
    assert state.paper.metadata.doi == "10.1234/printed.1"


def test_the_doi_field_source_names_the_selected_source_kind():
    from bibr.pipeline.stages.identity import doi_field_source

    assert doi_field_source("structured_metadata") == "native"
    assert doi_field_source("sentence") == "sentence"
    assert doi_field_source("text_layer") == "text_layer"


def test_only_the_identity_stage_writes_the_paper_doi():
    """No other module assigns a ``.doi`` or builds or copies metadata with one.

    The native JATS and HTML parsers record the DOI the input declares on their
    preparsed record, which the identity stage reads as structured evidence.
    The reference extractor writes a reference entry's own DOI, never the
    paper's.
    """
    import ast

    import bibr

    def names_doi(node) -> bool:
        return isinstance(node, ast.Constant) and node.value == "doi"

    evidence_writers = {"input/jats_native.py", "input/html_native.py"}
    # The reference line stream fills a parsed entry's DOI from its link annotation.
    reference_writers = {"extract/ref_extractor.py"}
    writers: set[tuple[str, int]] = set()
    root = Path(bibr.__file__).parent
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        relative = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            if any(isinstance(t, ast.Attribute) and t.attr == "doi" for t in targets):
                writers.add((relative, node.lineno))
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            doi_keyword = next((k for k in node.keywords if k.arg == "doi"), None)
            empty = (
                doi_keyword is not None
                and isinstance(doi_keyword.value, ast.Constant)
                and doi_keyword.value.value == ""
            )
            if name.endswith("PaperMetadata") and doi_keyword is not None and not empty:
                writers.add((relative, node.lineno))
            if name.split(".")[-1] == "replace" and doi_keyword is not None:
                writers.add((relative, node.lineno))
            if name == "setattr" and len(node.args) > 1 and names_doi(node.args[1]):
                writers.add((relative, node.lineno))
            if name.endswith("model_copy"):
                for keyword in node.keywords:
                    if keyword.arg == "update" and any(
                        names_doi(key) for key in getattr(keyword.value, "keys", ())
                    ):
                        writers.add((relative, node.lineno))

    assert {module for module, _line in writers} - evidence_writers - reference_writers == {
        "pipeline/stages/identity.py"
    }


def _ref(bib_id: int, *, title: str = "", doi: str | None = None, **fields):
    from bibr.models import PaperReference

    base = {"first_page": None, "volume": None, "authors": None, "year": None, "container": None}
    return PaperReference(bib_id=bib_id, title=title, doi=doi, **(base | fields))


async def test_identity_stage_takes_the_papers_own_doi_off_its_bibliography():
    from bibr.pipeline.stages.identity import IdentityValidationStage

    own = "10.1101/2026.01.02.12345678"
    paper = _paper(f"medRxiv preprint doi: https://doi.org/{own}; this version posted")
    paper.metadata.title = "Soluble markers of kidney injury"
    paper.metadata.references = [
        # the repeated preprint banner glued onto a printed entry's tail
        _ref(
            1,
            doi=own,
            url=f"https://doi.org/{own}",
            container="Kidney Int",
            year=2017,
            volume="91",
            first_page="1014",
        ),
        _ref(2, title="An atlas of healthy kidney cells", doi="10.1038/s41586-023-05769-3"),
        # an earlier version of this very work, cited by title
        _ref(3, title="Soluble markers of kidney injury", doi=own, year=2025),
    ]
    state = FileState(path=Path("paper.pdf"), paper=paper)

    await IdentityValidationStage().run(_ctx(state))

    assert paper.metadata.doi == own
    refs = paper.metadata.references
    assert [ref.bib_id for ref in refs] == [1, 2, 3]
    assert refs[0].doi is None and refs[0].url is None
    assert refs[0].container == "Kidney Int" and refs[0].first_page == "1014"
    assert refs[1].doi == "10.1038/s41586-023-05769-3"
    assert refs[2].doi == own


async def test_identity_stage_leaves_bibliography_dois_alone_without_an_own_doi():
    from bibr.pipeline.stages.identity import IdentityValidationStage

    paper = _paper("A paper with no source-visible DOI", doi="10.1234/stale")
    paper.metadata.references = [_ref(1, title="A study", doi="10.1234/stale")]
    state = FileState(path=Path("paper.pdf"), paper=paper)

    await IdentityValidationStage().run(_ctx(state))

    assert paper.metadata.doi == ""
    assert paper.metadata.references[0].doi == "10.1234/stale"


def _with_printed_citation(paper, doi: str):
    from bibr.extract.self_citation import PrintedCitation

    reference = _ref(
        1,
        title="A paper on identity",
        doi=doi,
        year=2020,
        container="Journal of Tests",
        volume="4",
        first_page="7",
    )
    paper.contents.printed_citation = PrintedCitation(
        (1,), "Citation:", False, "the line", reference
    )
    return paper


async def test_identity_stage_fills_empty_fields_from_a_citation_with_the_selected_doi():
    """The printed citation is checked against the DOI the identity stage selects."""
    from bibr.pipeline.stages.identity import IdentityValidationStage

    paper = _with_printed_citation(_paper("Article DOI: 10.1234/paper"), "10.1234/paper")
    state = FileState(path=Path("paper.pdf"), paper=paper)

    await IdentityValidationStage().run(_ctx(state))

    assert paper.metadata.doi == "10.1234/paper"
    receipt = paper.contents.printed_citation_receipt
    assert (receipt["check"], receipt["accepted"]) == ("doi_match", True)
    assert receipt["filled"] == ["journal", "published", "volume", "first_page"]
    assert (paper.metadata.journal, paper.metadata.published) == ("Journal of Tests", "2020")
    assert (paper.metadata.volume, paper.metadata.first_page) == ("4", "7")
    # The title was extracted, so it stays and the line's title is only compared.
    assert paper.metadata.title == "Paper"
    assert receipt["agreement"] == {"doi": "agree", "title": "disagree"}


async def test_identity_stage_takes_nothing_from_a_citation_with_another_doi():
    from bibr.pipeline.stages.identity import IdentityValidationStage

    paper = _with_printed_citation(_paper("Article DOI: 10.1234/paper"), "10.1234/other")
    state = FileState(path=Path("paper.pdf"), paper=paper)

    await IdentityValidationStage().run(_ctx(state))

    receipt = paper.contents.printed_citation_receipt
    assert (receipt["check"], receipt["accepted"], receipt["filled"]) == (
        "doi_mismatch",
        False,
        [],
    )
    assert paper.metadata.journal is None


async def test_a_running_head_reaches_the_record_through_both_stages():
    """Post-parse collects the heads that print a volume, the identity stage fills the record."""
    from bibr.pipeline.stages.identity import IdentityValidationStage
    from bibr.pipeline.stages.post_parse import post_parse

    contents = _paper("Article DOI: 10.1234/paper").contents
    contents.detected_headers = ["Journal of Tests (2026) 14:1934"] * 2
    paper = await post_parse(contents=contents, file_name="x.pdf", file_hash="a" * 16, no_llm=True)
    assert (paper.metadata.volume, paper.metadata.first_page) == (None, None)
    state = FileState(path=Path("paper.pdf"), paper=paper)

    await IdentityValidationStage().run(_ctx(state))

    assert (paper.metadata.volume, paper.metadata.first_page) == ("14", "1934")
    assert paper.metadata.journal == "Journal of Tests"

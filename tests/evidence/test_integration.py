"""Integration tests for ``bibr.evidence`` via ``Result``, ``bibr.*`` lazy API,
``.bibr`` archives, and Parquet ``tables/`` directories."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import bibr
from bibr.api import Result
from bibr.export.archive import write_archive
from bibr.export.tables import write_tables

_REPO = Path(__file__).resolve().parents[2]
_SAMPLE_PDF = _REPO / "bibr" / "data" / "sample_paper.pdf"
_FIXTURE = _REPO / "tests" / "fixtures" / "inspect_full_export.json"


def _valid_v13_export() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    data["source"]["sha256"] = hashlib.sha256(_SAMPLE_PDF.read_bytes()).hexdigest()
    data["source"]["input_format"] = "pdf"
    return data


def test_top_level_lazy_exports_stay_lazy():
    for name in (
        "locate_quote",
        "PaperLocator",
        "locate_findings",
        "render_crop",
        "render_view",
        "content_blocks",
        "compute_paper_checks",
    ):
        assert name in dir(bibr)

    code = (
        "import bibr, sys\n"
        "assert 'bibr.evidence' not in sys.modules\n"
        "fn = bibr.locate_quote\n"
        "for name in ['render_crop', 'render_view', 'content_blocks', 'Result']:\n"
        "    assert callable(getattr(bibr, name))\n"
        "assert not set(sys.modules) & {'torch', 'onnxruntime', 'pypdfium2', 'bibr.ocr'}\n"
        "assert callable(fn)\n"
        "assert 'bibr.pipeline' not in sys.modules\n"
        "assert 'bibr.document' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=_REPO,
    )
    assert proc.returncode == 0


def test_result_methods_locate_crop_and_view():
    export = _valid_v13_export()
    result = Result(export)

    first_sentence = export["text"][0]["text"]
    loc = result.locate_quote(first_sentence[:40])
    assert loc.status == "found"
    assert loc.matches[0].text_id == export["text"][0]["text_id"]

    crop = result.render_crop(_SAMPLE_PDF, page=1, dpi=96)
    assert crop.hash_status == "verified"
    assert crop.crops[0].page == 1

    blocks = result.content_blocks()
    assert blocks[0].kind == "header"
    assert blocks[1].kind == "checks"

    view = result.render_view()
    assert export["paper_id"] in view
    assert export["source"]["sha256"] in view


def test_cli_view_and_locate_from_archive_and_parquet_tables(tmp_path: Path):
    from bibr.local.cli.evidence import run_locate, run_view
    from bibr.local.cli.parser import _build_parser

    export = _valid_v13_export()
    pid = export["paper_id"]
    first_sentence = export["text"][0]["text"]

    # 1. .bibr archive
    archive_path = tmp_path / "corpus.bibr"
    write_archive([export], archive_path)

    parser = _build_parser()
    view_out = tmp_path / "from_archive.md"
    assert (
        run_view(
            parser.parse_args(["view", str(archive_path), "--paper-id", pid, "-o", str(view_out)])
        )
        == 0
    )
    assert pid in view_out.read_text(encoding="utf-8")

    # 2. Parquet tables/
    tables_dir = tmp_path / "tables"
    write_tables([export], tables_dir)

    view_parquet = tmp_path / "from_parquet.md"
    assert (
        run_view(
            parser.parse_args(["view", str(tables_dir), "--paper-id", pid, "-o", str(view_parquet)])
        )
        == 0
    )
    assert pid in view_parquet.read_text(encoding="utf-8")

    findings_path = tmp_path / "findings.jsonl"
    findings_path.write_text(
        json.dumps({"paper_id": pid, "quote": first_sentence[:40]}) + "\n",
        encoding="utf-8",
    )
    located_out = tmp_path / "located.jsonl"
    assert (
        run_locate(
            parser.parse_args(
                ["locate", str(tables_dir), str(findings_path), "-o", str(located_out)]
            )
        )
        == 0
    )
    rec = json.loads(located_out.read_text(encoding="utf-8").strip())
    assert rec["status"] == "found"
    assert rec["paper_id"] == pid


def test_synthetic_xml_evidence(tmp_path: Path):
    """Parse and export a single-sentence JATS paragraph without a model."""
    from bibr.export.json_export import export_paper_to_json
    from bibr.input.file import InputFile, InputFormat
    from bibr.input.jats_native import JatsParser
    from bibr.paper import Paper

    xml = """<article><front><article-meta>
    <title-group><article-title>Sensor readings</article-title></title-group>
    </article-meta></front>
    <body><sec id="s1" sec-type="results"><title>Results</title>
    <p>The signed difference was −0.82 with p &lt; 10<sup>−5</sup>.</p>
    <table-wrap id="t1"><label>Table 1</label>
    <caption><p>Differences by condition.</p></caption>
    <table><thead><tr><th>Condition</th><th>Difference</th></tr></thead>
    <tbody><tr><td>Cold</td><td>−0.82</td></tr></tbody></table>
    </table-wrap></sec></body></article>""".encode()
    parser = JatsParser(xml)
    contents = parser.parse()
    parser.apply_segmentation(
        contents, [[e.text] for e in parser.assembler.entries if e.needs_segmentation]
    )
    parser.create_content_sections(contents)
    sha = hashlib.sha256(xml).hexdigest()
    source = InputFile(
        "sensor.xml", input_format=InputFormat(".xml", "application/xml", "xml"), sha256=sha
    )
    data = export_paper_to_json(
        Paper(source, contents=contents, metadata=contents.preparsed_metadata)
    )
    result = Result(data)

    assert data["schema_version"] == "13.0"
    assert data["source"]["input_format"] == "jats"
    assert data["source"]["sha256"] == sha
    probe = "The signed difference was −0.82 with p < 10⁻⁵."
    for suffix in (".json", ".bibr"):
        saved = result.save(tmp_path / ("sensor" + suffix))
        reloaded = bibr.Result.load(saved)
        located = reloaded.locate_quote(probe)
        assert located.source_sha256 == sha and located.status == "found"
        (hit,) = located.matches
        assert hit.text_id == hit.section_id == 1 and hit.page is None
        assert data["text"][0]["text"][hit.start : hit.end] == hit.matched_text
        assert reloaded.locate_quote(probe.replace("−0.82", "0.82")).sign_or_operator_diff
        (row,) = reloaded.locate_quote("Cold | −0.82").matches
        assert (row.table_id, row.row_index, row.section_id, row.page) == (1, 1, 1, None)
        (caption,) = reloaded.locate_quote("Differences by condition.").matches
        assert (caption.text_id, caption.table_id, caption.section_id) == (2, 1, 1)
        assert reloaded.locate_quote("Sensor readings").matches[0].page is None
        view = reloaded.render_view()
        assert "10⁻⁵" in view or "10<sup>−5</sup>" in view
        assert "crop unavailable" in view
        assert "[S1 results]" in view and "[TBL1]" in view and sha in view
        assert all(block.page is None for block in reloaded.content_blocks())
        with pytest.raises(ValueError, match="source PDF"):
            reloaded.render_crop(_SAMPLE_PDF, table_id=1)


def _cli(*argv: str | Path, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", "from bibr.local.cli import main; main()", *map(str, argv)],
        cwd=_REPO,
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def test_sharded_batch_and_cli_reject_wrong_source(tmp_path: Path):
    export = _valid_v13_export()
    pid = export["paper_id"]
    quote = export["text"][0]["text"][:40]
    older = _valid_v13_export()
    older["source"]["sha256"] = "0" * 64
    other = {**older, "paper_id": "second"}
    batch = tmp_path / "batch"
    shards = batch / "shards"
    shards.mkdir(parents=True)
    write_archive([older, other], shards / "part-00001.bibr")
    write_archive([export], shards / "part-00002.bibr")
    (batch / "run_info.json").write_text("{}", encoding="utf-8")
    (batch / "outcomes.jsonl").write_text("{}\n", encoding="utf-8")

    assert bibr.Result.load(shards, paper_id=pid).locate_quote(quote).status == "found"
    assert _cli("view", batch).returncode != 0
    blocks = _cli("view", batch, "--paper-id", pid, "--blocks")
    assert blocks.returncode == 0, blocks.stderr
    assert json.loads(blocks.stdout)[0]["source_sha256"] == export["source"]["sha256"]
    findings = [
        {"paper_id": pid, "quote": quote, "source_sha256": d["source"]["sha256"]}
        for d in (export, older)
    ]
    output = _cli("locate", batch, "-", stdin=json.dumps(findings))
    assert output.returncode == 0, output.stderr
    rows = [json.loads(line) for line in output.stdout.splitlines()]
    assert [r["status"] for r in rows] == ["found", "source_mismatch"]
    assert rows[1]["matches"] == []
    target = tmp_path / "crop"
    assert (
        _cli(
            "crop", batch, _SAMPLE_PDF, "--paper-id", "second", "--page", "1", "-o", target
        ).returncode
        != 0
    )
    assert not target.exists()
    ok = _cli("crop", batch, _SAMPLE_PDF, "--paper-id", pid, "--page", "1", "-o", target)
    assert ok.returncode == 0, ok.stderr
    assert (
        json.loads((target / "crop.json").read_text(encoding="utf-8"))["hash_status"] == "verified"
    )


def test_duplicate_ids_and_mixed_corpora_are_not_silently_selected(tmp_path: Path):
    from bibr.local.cli.evidence import run_view
    from bibr.local.cli.parser import _build_parser

    parser = _build_parser()
    export = _valid_v13_export()
    folder = tmp_path / "inputs"
    folder.mkdir()
    result = Result(export)
    result.save(folder / "a.json")
    result.save(folder / "b.json")
    args = parser.parse_args(["view", str(folder), "--paper-id", export["paper_id"]])
    assert run_view(args) != 0
    result.save(folder / "c.bibr")
    assert run_view(args) != 0


def test_parquet_batch_and_missing_pdf(tmp_path: Path):
    from bibr.local.cli.evidence import run_crop, run_view
    from bibr.local.cli.parser import _build_parser

    parser = _build_parser()
    export = _valid_v13_export()
    pid = export["paper_id"]
    batch = tmp_path / "batch"
    write_tables([export], batch / "tables")
    result = bibr.Result.from_tables(batch / "tables", pid)
    assert result.render_view() == bibr.render_view(export)
    out = tmp_path / "view.md"
    assert run_view(parser.parse_args(["view", str(batch), "--paper-id", pid, "-o", str(out)])) == 0
    assert out.read_text(encoding="utf-8") == result.render_view()
    target = tmp_path / "crop"
    args = parser.parse_args(
        ["crop", str(batch), str(tmp_path / "missing.pdf"), "--page", "1", "-o", str(target)]
    )
    assert run_crop(args) != 0
    assert not target.exists()

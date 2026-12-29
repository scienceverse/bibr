"""Executable checks for opt-in integration clients and the local API example."""

from __future__ import annotations

import ast
import inspect
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).parents[1]


def _no_request(*_args, **_kwargs):
    pytest.fail(
        "Missing platform credentials must fail before HTTP client construction or requests"
    )


def _notebook_code(path: str):
    notebook = json.loads((ROOT / path).read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


@pytest.mark.parametrize(
    "path",
    [
        "examples/platform/python_platform_demo.ipynb",
        "notebooks/colab_quickstart.ipynb",
        "notebooks/python_api_demo.ipynb",
        "notebooks/python_library_demo.ipynb",
    ],
)
def test_public_notebooks_have_no_saved_extractions(path):
    notebook = json.loads((ROOT / path).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert not cell.get("outputs")
            assert cell.get("execution_count") is None


def test_colab_quickstart_notebook_cells_parse_and_avoid_magics():
    """Every code cell in the official Colab quickstart is valid pure Python."""
    cells = _notebook_code("notebooks/colab_quickstart.ipynb")
    assert len(cells) >= 4
    for idx, code in enumerate(cells):
        ast.parse(code, filename=f"colab_quickstart.ipynb#cell-{idx}")


@pytest.mark.parametrize(
    "nb_path",
    [
        "notebooks/colab_quickstart.ipynb",
        "notebooks/colab_large_scale_validation.ipynb",
    ],
)
def test_colab_form_fields_end_with_their_annotation(nb_path):
    # Colab treats typed fields as plain text if a comment follows #@param.
    cells = _notebook_code(nb_path)
    params = [line for code in cells for line in code.splitlines() if "#@param" in line]
    assert params
    assert all(line.rstrip().endswith(("}", "]")) for line in params)
    if nb_path.endswith("colab_quickstart.ipynb"):
        assert {line.split()[0] for line in params if 'type:"boolean"' in line} == {
            "USE_GPU",
            "CACHE_MODELS_ON_DRIVE",
            "EXPORT_JSON_AND_BIBTEX",
        }


def test_platform_notebook_requires_key_before_client(monkeypatch):
    monkeypatch.delenv("PLATFORM_API_KEY", raising=False)
    monkeypatch.setattr(httpx, "Client", _no_request)
    with pytest.raises(ValueError, match="Set PLATFORM_API_KEY"):
        # Run only the committed example, with HTTP construction blocked above.
        # nosemgrep: python.lang.security.audit.exec-detected.exec-detected
        exec(_notebook_code("examples/platform/python_platform_demo.ipynb")[0], {})  # noqa: S102 - repository notebook under test


def test_local_api_notebook_sends_bearer_and_reads_current_export(monkeypatch, tmp_path, capsys):
    paper = tmp_path / "paper.pdf"
    paper.write_bytes(b"synthetic upload")
    monkeypatch.setenv("PAPER_PATH", str(paper))
    monkeypatch.setenv("BIBR_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("BIBR_API_URL", "http://localhost:8000")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    export = {
        "paper_id": "synthetic",
        "metadata": {"title": "Example", "doi": None, "keywords": []},
        "author": [{"author_id": 1, "given": "Ada", "family": "Example"}],
        "affiliation": [{"affiliation_id": 1, "text": "Example University", "author_ids": [1]}],
        "section": [{"section_id": 1, "header": "Methods", "section_type": "method"}],
        "bib": [{"bib_id": 1, "authors": "Example A", "year": 2026, "title": "Reference"}],
        "extraction": {
            "diagnostics": {
                "section_classification": [{"section_id": 1, "score": 0.9, "source": "model"}]
            }
        },
    }
    requests = []

    def fake_request(url, **kwargs):
        requests.append((url, kwargs))
        body = export if url.endswith("/papers/extract") else {"status": "ready"}
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_request)
    monkeypatch.setattr(httpx, "post", fake_request)
    namespace = {}
    for code in _notebook_code("notebooks/python_api_demo.ipynb"):
        # Run only the committed example against the mocked HTTP client above.
        # nosemgrep: python.lang.security.audit.exec-detected.exec-detected
        exec(code, namespace)  # noqa: S102 - repository notebook with mocked HTTP
    assert namespace["data"] == export
    # Affiliations are joined to their authors through author_ids.
    assert "Ada Example — Example University" in capsys.readouterr().out
    assert len(requests) == 3
    assert all(
        kwargs["headers"] == {"Authorization": "Bearer synthetic-test-key"}
        for _, kwargs in requests
    )
    Path(namespace["output_path"]).unlink()


@pytest.mark.parametrize("use_supplied_path", [False, True])
async def test_library_notebook_uses_public_async_api(monkeypatch, tmp_path, use_supplied_path):
    """Run every cell in a live event loop with extraction mocked at the public API."""
    import bibr

    export = json.loads((ROOT / "tests/fixtures/inspect_full_export.json").read_text())
    export["metadata"]["paper_type_confidence"] = None
    export["metadata"]["oecd_confidence"] = None
    export["table"][0]["contents"] = [["Example", "Value"], ["A", "1"]]
    if use_supplied_path:
        export["text"] = []
        export["bib_match"] = []
        expected_path = tmp_path / "caller.pdf"
        expected_path.write_bytes(b"synthetic upload")
        monkeypatch.setenv("PAPER_PATH", str(expected_path))
    else:
        monkeypatch.delenv("PAPER_PATH", raising=False)
        expected_path = ROOT / "bibr/data/sample_paper.pdf"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    result = bibr.Result(export)
    calls = []

    async def fake_achew_file(path):
        assert Path(path) == expected_path
        assert Path(path).is_file()
        calls.append("single")
        return result

    class FakeChewer:
        def __init__(self, *, memory):
            assert memory == "balanced"

        async def __aenter__(self):
            calls.append("enter")
            return self

        async def __aexit__(self, *_exc):
            calls.append("close")

        async def achew_many(self, paths):
            assert paths == [expected_path]
            assert all(Path(path).is_file() for path in paths)
            calls.append("batch")
            if use_supplied_path:
                return [bibr.ChewFailure(str(expected_path), "Example extraction failure")]
            return [result]

    monkeypatch.setattr(bibr, "achew_file", fake_achew_file)
    monkeypatch.setattr(bibr, "Chewer", FakeChewer)
    displayed = []
    namespace = {"display": displayed.append}
    for code in _notebook_code("notebooks/python_library_demo.ipynb"):
        cell = compile(code, "python_library_demo.ipynb", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        # Evaluate the committed example to support its top-level await; extraction is mocked.
        # nosemgrep: python.lang.security.audit.eval-detected.eval-detected
        outcome = eval(cell, namespace)  # noqa: S307 - repository notebook with mocked extraction
        if inspect.isawaitable(outcome):
            await outcome

    assert calls == ["single", "enter", "batch", "close"]
    assert namespace["result"] is result
    assert json.loads(namespace["output_path"].read_text()) == result.data
    assert len(displayed) == (1 if use_supplied_path else 2)


def _example_export():
    """Export a reported statistic and a linked display equation on the same page."""
    from bibr.export.json_export import export_paper_to_json
    from bibr.export.models import PaperExport
    from bibr.paper_contents import PaperSentence, PaperXref
    from tests.export.conftest import _demo_paper

    paper = _demo_paper(with_refs=True)
    paper.extraction["settings"]["mode"] = "standard"
    paper.contents.sentences[1].text += " Equation (1) gave t(28) = 3.42."
    paper.contents.sentences.append(
        PaperSentence(
            text_id=3,
            text="x=y",
            section_id=2,
            paragraph_id=3,
            page_number=2,
            is_display_formula=True,
            formula_label="1",
        )
    )
    paper.contents.xrefs.append(
        PaperXref(1, "equation", "Equation (1)", text_id=2, native_target_id=3)
    )
    payload = export_paper_to_json(paper)
    PaperExport.model_validate(payload)
    return payload


def _fenced_examples(path, language):
    doc = (ROOT / path).read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```", doc, re.MULTILINE | re.DOTALL)


def test_readme_excerpt_uses_exported_fields_and_exact_stat_span():
    example = json.loads(_fenced_examples("README.md", "json")[0])
    payload = _example_export()
    assert example["schema_version"] == payload["schema_version"]
    assert example.keys() <= payload.keys()
    for name, rows in example.items():
        if isinstance(rows, list) and rows:
            assert rows[0].keys() <= payload[name][0].keys()
    assert example["metadata"].keys() <= payload["metadata"].keys()
    for name, fields in example["extraction"].items():
        assert fields.keys() <= payload["extraction"][name].keys()
    stat = example["stat"][0]
    sentence = next(row for row in example["text"] if row["text_id"] == stat["text_id"])
    assert sentence["text"][stat["start"] : stat["end"]] == stat["verbatim"]


def test_output_guide_reads_real_json_and_flat_tables(tmp_path, monkeypatch, capsys):
    import bibr

    monkeypatch.chdir(tmp_path)
    result = bibr.Result(_example_export())
    result.save("sample.json")
    bibr.write_tables([result], "tables/")
    namespace = {}
    for code in _fenced_examples("docs/getting-started/output.md", "python"):
        # nosemgrep: python.lang.security.audit.exec-detected.exec-detected
        exec(code, namespace)  # noqa: S102 - committed guide with temporary exports
    output = capsys.readouterr().out
    assert "t(28) = 3.42 | page 2" in output
    assert "Equation (1) x=y Results" in output
    assert "A Prior Study" in output


def _colab_namespace(setup_code, monkeypatch):
    import importlib.util
    import sys
    from unittest.mock import MagicMock

    # Keep the actual helper functions without running the installer or importing IPython.
    setup = ast.parse(setup_code)
    setup.body = [
        node
        for node in setup.body
        if isinstance(node, ast.Import | ast.FunctionDef)
        or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "EXPORT_SCRIPT")
    ]
    namespace = {"Path": Path, "PY": sys.executable, "USE_WARM_SERVER": True, "BIBR_ENV": {}}
    # nosemgrep: python.lang.security.audit.exec-detected.exec-detected
    exec(compile(setup, "colab_quickstart.ipynb", "exec"), namespace)  # noqa: S102
    namespace.update(
        ensure_warm_server=lambda: "http://localhost:8200",
        HTML=str,
        display=lambda frame: None,
    )
    if importlib.util.find_spec("duckdb") is None:
        # Only the optional table previews need DuckDB. Check the real files below.
        monkeypatch.setitem(sys.modules, "duckdb", MagicMock())
    return namespace


def test_colab_upload_isolates_runs_and_keeps_both_same_stem_files(tmp_path, monkeypatch):
    """Run the notebook upload and Parquet exporter with the browser and worker mocked."""
    import io
    import os
    import sys
    import urllib.request
    import zipfile
    from email import policy
    from email.parser import BytesParser
    from types import SimpleNamespace

    import pyarrow.parquet as pq

    cells = _notebook_code("notebooks/colab_quickstart.ipynb")
    namespace = _colab_namespace(cells[0], monkeypatch)
    folder = tmp_path / "O'Brien"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))

    stem = "O'Brien" if os.name == "nt" else 'O\'Brien "trial"'
    names = [f"{stem}.pdf", f"{stem}.docx"]

    def upload(target_dir):
        dest = Path(target_dir)
        dest.mkdir()
        for name in names:
            (dest / name).write_bytes(b"synthetic upload")
        return {str(dest / name): b"synthetic upload" for name in names}

    monkeypatch.setitem(
        sys.modules, "google.colab", SimpleNamespace(files=SimpleNamespace(upload=upload))
    )
    payload = _example_export()

    def worker(request, timeout):
        header = f"Content-Type: {request.get_header('Content-type')}\r\n\r\n".encode()
        message = BytesParser(policy=policy.default).parsebytes(header + request.data)
        (part,) = message.iter_parts()
        assert part.get_payload(decode=True) == b"synthetic upload"
        name = part.get_filename()
        assert name in names
        # The same bytes receive the same worker ID regardless of filename.
        payload["source"].update(file_name=name, input_format=Path(name).suffix[1:])
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(urllib.request, "urlopen", worker)
    cell = next(code for code in cells if "colab_files.upload(" in code)
    for count in (2, 1, 0):
        del names[count:]
        # nosemgrep: python.lang.security.audit.exec-detected.exec-detected
        exec(cell, namespace)  # noqa: S102 - committed notebook with mocked upload and worker
        bundle = namespace["BUNDLE_ZIP"]
        if not count:
            assert bundle is None
            continue
        if count == 2:
            first = bundle
        else:
            assert first.parent != bundle.parent and first.is_file()
        with zipfile.ZipFile(bundle) as archive:
            exports = [
                json.loads(archive.read(p)) for p in archive.namelist() if p.endswith(".json")
            ]
            table = pq.read_table(io.BytesIO(archive.read("tables/paper.parquet")))
            assert archive.read("references.bib")
        assert len(exports) == table.num_rows == count
        assert (
            [p["source"]["file_name"] for p in exports] == names == table["file_name"].to_pylist()
        )
        ids = [p["paper_id"] for p in exports]
        assert len(set(ids)) == count and ids == table["paper_id"].to_pylist()
        assert ids[0] == payload["paper_id"]
        if count == 2:
            assert exports[1]["extraction"]["converter"]["name"] == "bibr-colab-quickstart"


def test_colab_quickstart_quarantine_receipt_propagates_resolved_path(tmp_path, monkeypatch):
    """When custom-OCR CLI output is quarantined, extract_paper returns the
    resolved quarantine path so export_outputs and ZIP bundling succeed."""
    import sys
    import zipfile
    from types import SimpleNamespace

    cells = _notebook_code("notebooks/colab_quickstart.ipynb")
    namespace = _colab_namespace(cells[0], monkeypatch)
    namespace["USE_WARM_SERVER"] = False
    namespace["MODE_ARGS"] = ["--standard", "--ocr", "gemini"]

    folder = tmp_path / "quarantine_test"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))

    payload = _example_export()
    payload["paper_id"] = "quarantined-paper"
    payload["source"].update(file_name="paper.pdf", input_format="pdf")

    def fake_run_bibr(_cmd, _paper_path, *args, **_kwargs):
        out_idx = args.index("-o") + 1
        out_json = Path(args[out_idx])
        q_dir = out_json.parent / "_quarantine"
        q_dir.mkdir(exist_ok=True)
        q_path = q_dir / out_json.name
        q_path.write_text(json.dumps(payload), encoding="utf-8")
        receipt = out_json.with_name(out_json.name + ".receipt.json")
        receipt.write_text(
            json.dumps({"disposition": "quarantine", "destination_path": str(q_path)}),
            encoding="utf-8",
        )

    namespace["run_bibr"] = fake_run_bibr

    def upload(target_dir):
        dest = Path(target_dir)
        dest.mkdir()
        (dest / "paper.pdf").write_bytes(b"%PDF-1.4\n")
        return {str(dest / "paper.pdf"): b"%PDF-1.4\n"}

    monkeypatch.setitem(
        sys.modules, "google.colab", SimpleNamespace(files=SimpleNamespace(upload=upload))
    )
    cell = next(code for code in cells if "colab_files.upload(" in code)
    # nosemgrep: python.lang.security.audit.exec-detected.exec-detected
    exec(cell, namespace)  # noqa: S102 - committed notebook under test

    bundle = namespace["BUNDLE_ZIP"]
    assert bundle is not None and bundle.is_file()
    with zipfile.ZipFile(bundle) as archive:
        json_names = [n for n in archive.namelist() if n.endswith(".json")]
        assert len(json_names) == 1
        exported = json.loads(archive.read(json_names[0]))
        assert exported["paper_id"] == "quarantined-paper"


def test_colab_large_scale_validation_cache_guard_and_manifest_outside_results(tmp_path):
    """Verify colab_large_scale_validation.ipynb keeps expected_ids.json out of
    RUN_OUT_DIR (so evaluation.evaluate never globs it) and handles malformed
    cached source blocks without raising."""
    cells = _notebook_code("notebooks/colab_large_scale_validation.ipynb")
    extract_code = next(c for c in cells if "def _cached_matches(" in c)
    eval_code = next(c for c in cells if '"-m", "evaluation.evaluate"' in c)
    assert 'EXPECTED_IDS_FILE = SCORE_DIR / "expected_ids.json"' in extract_code
    assert 'SCORE_DIR / "scored_results"' in extract_code
    assert '"--max-missing-rate", "0"' in eval_code
    assert '"--max-unmatched", "0"' in eval_code
    assert "expected_ids_sha256" in eval_code

    # Extract and exercise _cached_matches directly from the notebook AST.
    tree = ast.parse(extract_code)
    fn_node = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_cached_matches"
    )
    ns = {"Path": Path, "gzip": __import__("gzip"), "json": json, "GZIP_OUTPUT": False}
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    # nosemgrep: python.lang.security.audit.exec-detected.exec-detected
    exec(compile(mod, "colab_large_scale_validation.ipynb", "exec"), ns)  # noqa: S102
    cached_matches = ns["_cached_matches"]

    bad_source = tmp_path / "bad_source.json"
    bad_source.write_text(json.dumps({"source": "invalid", "pad": "x" * 200}), encoding="utf-8")
    assert cached_matches(bad_source, "abc") is False

    good = tmp_path / "good.json"
    good.write_text(json.dumps({"source": {"sha256": "abc"}, "pad": "x" * 200}), encoding="utf-8")
    assert cached_matches(good, "abc") is True
    assert cached_matches(good, "different") is False

    # Synthetic end-to-end check: exact CLI command with expected_ids.json in SCORE_DIR succeeds.
    import sys

    results_dir = tmp_path / "scored_results"
    gold_dir = tmp_path / "gold"
    score_dir = tmp_path / "scores"
    for d in (results_dir, gold_dir, score_dir):
        d.mkdir()
    doc = _example_export()
    doc["paper_id"] = "p1"
    (results_dir / "p1.json").write_text(json.dumps(doc), encoding="utf-8")
    (gold_dir / "p1.json").write_text(json.dumps(doc), encoding="utf-8")
    manifest = score_dir / "expected_ids.json"
    manifest.write_text(json.dumps(["p1"]), encoding="utf-8")
    out_score = score_dir / "core_v8.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.evaluate",
            "--results-dir",
            str(results_dir),
            "--gold-dir",
            str(gold_dir),
            "--expected-ids",
            str(manifest),
            "--max-missing-rate",
            "0",
            "--max-unmatched",
            "0",
            "--output",
            str(out_score),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    metrics = json.loads(out_score.read_text(encoding="utf-8"))
    assert metrics["expected_ids_sha256"]
    assert metrics["missing_rate"] == 0.0


def test_colab_batch_queries_only_use_current_paper_parts(tmp_path):
    pytest.importorskip("duckdb")
    from bibr.export.tables import StreamingTablesWriter

    payload = _example_export()
    with StreamingTablesWriter(
        tmp_path / "tables", papers_per_shard=1, allow_duplicate_ids=True
    ) as writer:
        writer.add(payload)
        writer.add({**payload, "paper_id": "other"})
        writer.add({**payload, "stat": [], "url": []})

    frames = []
    namespace = {"DRIVE_OUTPUT_DIR": tmp_path, "display": frames.append}
    code = next(
        cell
        for cell in _notebook_code("notebooks/colab_quickstart.ipynb")
        if "Explore the batch Parquet corpus" in cell
    )
    # nosemgrep: python.lang.security.audit.exec-detected.exec-detected
    exec(code, namespace)  # noqa: S102 - committed notebook with temporary Parquet files
    overview, _, stats, urls = frames
    assert overview["papers"].sum() == 2
    assert stats["paper_id"].tolist() == ["other"]
    assert "t(28) = 3.42" in stats["text"][0]
    assert urls["links"].sum() == 1


def test_r_helper_preserves_nullable_metadata_and_current_media(tmp_path):
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript is not installed")
    probe = subprocess.run(
        [rscript, "-e", 'quit(status=if (requireNamespace("jsonlite", quietly=TRUE)) 0 else 1)'],
        capture_output=True,
        check=False,
    )
    if probe.returncode:
        pytest.skip("R jsonlite is not installed")
    fixture = tmp_path / "paper.json"
    fixture.write_text(
        json.dumps(
            {
                "paper_id": "synthetic",
                "metadata": {"title": "Example", "doi": None, "keywords": []},
                "figure": [{"figure_id": 1}],
                "subject": [],
                "contributor": [],
                "stat": [{"stat_id": 1}],
                "equation": [],
                "bib": [],
                "validation": {"errors": 0},
            }
        )
    )
    result = subprocess.run(
        [
            rscript,
            "-e",
            (
                "args <- commandArgs(TRUE); source(args[1]); x <- read_bibr_json(args[2]); "
                'stopifnot(x$paper_id == "synthetic", x$metadata$title == "Example", is.null(x$metadata$doi), '
                "is.data.frame(x$subject), is.data.frame(x$contributor), "
                "nrow(x$stat) == 1, nrow(x$equation) == 0, "
                "nrow(x$figure) == 1, nrow(x$bib) == 0, x$validation$errors == 0)"
            ),
            str(ROOT / "scripts/read_json_response.R"),
            str(fixture),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

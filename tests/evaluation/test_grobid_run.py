"""The GROBID runner against a mocked GROBID server: retries, failures, manifest."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest

from evaluation.evaluate import load_expected_ids
from evaluation.grobid_run import GROBID_PARAMETERS, Job, discover, main, process, run
from evaluation.grobid_tei import FAILED_SUFFIX, MANIFEST_NAME, TEI_SUFFIX, convert_directory

TEI = b"""<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc><titleStmt>
<title level="a" type="main">A synthetic title</title></titleStmt></fileDesc></teiHeader>
<text><body/><back/></text></TEI>"""


def grobid(*responses, seen=None):
    """A client whose server answers the processing endpoint with *responses* in turn."""
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/isalive":
            return httpx.Response(200, text="true")
        if request.url.path == "/api/version":
            return httpx.Response(200, text="0.9.1")
        if seen is not None:
            seen.append(request)
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://grobid.test")


@pytest.fixture
def pdfs(tmp_path):
    directory = tmp_path / "pdfs"
    directory.mkdir()
    for name in ("a", "b"):
        (directory / f"{name}.pdf").write_bytes(f"%PDF-1.7 synthetic {name}".encode())
    return directory


def no_sleep(_seconds):
    return None


class TestProcess:
    def test_success_writes_tei_and_digests(self, pdfs, tmp_path):
        seen = []
        record = process(
            Job("a", pdfs / "a.pdf"),
            tmp_path,
            client=grobid(httpx.Response(200, content=TEI), seen=seen),
            attempts=3,
        )
        data = (pdfs / "a.pdf").read_bytes()
        assert record["status"] == "ok" and record["attempts"] == 1 and record["error"] is None
        assert record["sha256"] == hashlib.sha256(data).hexdigest()
        assert record["md5"] == hashlib.md5(data, usedforsecurity=False).hexdigest()
        assert record["wall_seconds"] is not None and record["http_status"] == 200
        assert (tmp_path / f"a{TEI_SUFFIX}").read_bytes() == TEI
        body = seen[0].content
        for name, value in GROBID_PARAMETERS.items():
            assert f'name="{name}"\r\n\r\n{value}\r\n'.encode() in body
        assert b'name="input"; filename="a.pdf"' in body

    def test_busy_server_is_retried(self, pdfs, tmp_path):
        slept = []
        client = grobid(httpx.Response(503), httpx.Response(200, content=TEI))
        record = process(
            Job("a", pdfs / "a.pdf"), tmp_path, client=client, attempts=3, sleep=slept.append
        )
        assert (record["status"], record["attempts"]) == ("ok", 2)
        assert len(slept) == 1 and 1.0 <= slept[0] <= 2.0

    def test_connection_errors_are_retried(self, pdfs, tmp_path):
        client = grobid(httpx.ConnectError("refused"), httpx.Response(200, content=TEI))
        record = process(
            Job("a", pdfs / "a.pdf"), tmp_path, client=client, attempts=2, sleep=no_sleep
        )
        assert record["status"] == "ok" and record["attempts"] == 2

    def test_persistent_server_error_fails_with_a_marker(self, pdfs, tmp_path):
        client = grobid(httpx.Response(500, text="[GENERAL] An exception occurred"))
        record = process(
            Job("a", pdfs / "a.pdf"), tmp_path, client=client, attempts=3, sleep=no_sleep
        )
        assert (record["status"], record["attempts"], record["http_status"]) == ("failed", 3, 500)
        assert record["error"].startswith("HTTP 500")
        assert not (tmp_path / f"a{TEI_SUFFIX}").exists()
        marker = json.loads((tmp_path / f"a{FAILED_SUFFIX}").read_text())
        assert marker["paper_id"] == "a" and marker["status"] == "failed"

    def test_client_error_is_not_retried(self, pdfs, tmp_path):
        record = process(
            Job("a", pdfs / "a.pdf"),
            tmp_path,
            client=grobid(httpx.Response(400)),
            attempts=3,
            sleep=no_sleep,
        )
        assert (record["status"], record["attempts"]) == ("failed", 1)

    @pytest.mark.parametrize(
        ("response", "error", "attempts"),
        [
            (httpx.Response(204), "GROBID returned no content", 1),
            (httpx.Response(200, text="<html>proxy error</html>"), "the response is not TEI", 2),
        ],
    )
    def test_empty_or_foreign_responses_fail(self, pdfs, tmp_path, response, error, attempts):
        record = process(
            Job("a", pdfs / "a.pdf"), tmp_path, client=grobid(response), attempts=2, sleep=no_sleep
        )
        assert (record["status"], record["error"], record["attempts"]) == (
            "failed",
            error,
            attempts,
        )

    @pytest.mark.parametrize(
        "error", [httpx.DecodingError("bad gzip"), httpx.TooManyRedirects("redirect loop")]
    )
    def test_other_http_errors_fail_the_paper_without_retry(self, pdfs, tmp_path, error):
        record = process(
            Job("a", pdfs / "a.pdf"), tmp_path, client=grobid(error), attempts=3, sleep=no_sleep
        )
        assert (record["status"], record["attempts"]) == ("failed", 1)
        assert record["error"].startswith(type(error).__name__)
        assert (tmp_path / f"a{FAILED_SUFFIX}").is_file()

    def test_unreadable_pdf_is_a_failure(self, pdfs, tmp_path):
        record = process(
            Job("a", pdfs / "vanished.pdf"),
            tmp_path,
            client=grobid(httpx.Response(200, content=TEI)),
            attempts=1,
        )
        assert record["status"] == "failed" and record["error"].startswith("FileNotFoundError")
        assert (tmp_path / f"a{FAILED_SUFFIX}").is_file()

    def test_missing_pdf_is_a_failure_not_a_skip(self, tmp_path):
        record = process(
            Job("gone", None), tmp_path, client=grobid(httpx.Response(200, content=TEI)), attempts=1
        )
        assert record["status"] == "failed" and record["error"] == "no PDF for this paper id"
        assert (tmp_path / f"gone{FAILED_SUFFIX}").is_file()


def test_discover_keeps_expected_ids_without_a_pdf(pdfs):
    assert discover(pdfs) == [Job("a", pdfs / "a.pdf"), Job("b", pdfs / "b.pdf")]
    assert discover(pdfs, {"b", "gone"}) == [Job("b", pdfs / "b.pdf"), Job("gone", None)]


def test_run_manifest_counts_every_paper_and_feeds_the_evaluator(pdfs, tmp_path):
    out = tmp_path / "tei"
    jobs = discover(pdfs, {"a", "b", "gone"})

    def handler(request: httpx.Request) -> httpx.Response:
        if b'filename="b.pdf"' in request.content:
            return httpx.Response(500)
        return httpx.Response(200, content=TEI)

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://grobid.test")
    manifest = run(
        jobs,
        out,
        client=client,
        header={"grobid": {"version": "0.9.1"}},
        workers=2,
        attempts=2,
        sleep=no_sleep,
    )
    assert manifest["ids"] == ["a", "b", "gone"]
    assert manifest["counts"] == {"ok": 1, "failed": 2, "pending": 0}
    assert manifest["grobid"] == {"version": "0.9.1"}
    saved = json.loads((out / MANIFEST_NAME).read_text())
    assert [p["status"] for p in saved["papers"]] == ["ok", "failed", "failed"]
    assert load_expected_ids(str(out / MANIFEST_NAME)) == {"a", "b", "gone"}

    summary = convert_directory(out, tmp_path / "json")
    assert summary.converted == ["a"]
    assert set(summary.failed) == {"b", "gone"}
    payload = json.loads((tmp_path / "json" / "a.json").read_text())
    assert payload["source"]["file_name"] == "a.pdf"
    assert payload["source"]["sha256"] == saved["papers"][0]["sha256"]


def test_one_bad_paper_does_not_stop_the_run(pdfs, tmp_path):
    jobs = [Job("a", pdfs / "a.pdf"), Job("b", pdfs / "b.pdf"), Job("c", pdfs / "vanished.pdf")]

    def handler(request: httpx.Request) -> httpx.Response:
        if b'filename="b.pdf"' in request.content:
            raise httpx.DecodingError("bad gzip", request=request)
        return httpx.Response(200, content=TEI)

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://grobid.test")
    manifest = run(jobs, tmp_path / "tei", client=client, header={}, workers=2, attempts=2)
    assert manifest["counts"] == {"ok": 1, "failed": 2, "pending": 0}
    assert [p["status"] for p in manifest["papers"]] == ["ok", "failed", "failed"]


def test_resume_keeps_finished_papers(pdfs, tmp_path):
    out = tmp_path / "tei"
    jobs = discover(pdfs)
    first = run(jobs, out, client=grobid(httpx.Response(200, content=TEI)), header={}, attempts=1)
    previous = {p["paper_id"]: p for p in first["papers"]}
    seen = []
    second = run(
        jobs,
        out,
        client=grobid(httpx.Response(500), seen=seen),
        header={},
        attempts=1,
        previous=previous,
    )
    assert seen == [] and second["counts"]["ok"] == 2


def _mock_clients(monkeypatch, handler):
    """Route the CLI's httpx.Client through *handler* instead of the network."""
    real = httpx.Client

    def client(**kwargs):
        return real(transport=httpx.MockTransport(handler), base_url=kwargs["base_url"])

    monkeypatch.setattr("evaluation.grobid_run.httpx.Client", client)


def _grobid_server(state):
    """A GROBID that reports ``state["version"]`` and answers every PDF with TEI.

    A PDF named in ``state["reject"]`` gets a 400, which is not retried.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, text=state["version"])
        if request.method == "POST":
            for name in state.get("reject", ()):
                if f'filename="{name}"'.encode() in request.content:
                    return httpx.Response(400)
            return httpx.Response(200, content=TEI)
        return httpx.Response(200, content=b"true")

    return handler


def test_cli_resume_refuses_another_grobid_or_parameter_set(pdfs, tmp_path, monkeypatch, capsys):
    state = {"version": "0.9.0", "reject": ["b.pdf"]}
    _mock_clients(monkeypatch, _grobid_server(state))
    out = tmp_path / "tei"
    ids = str(_ids(tmp_path, "a", "b"))
    argv = ["--grobid-url", "http://grobid.test", "--pdf-dir", str(pdfs), "--ids-file", ids]
    argv += ["--out", str(out)]
    assert main([*argv, "--grobid-image", "g:0.9.0"]) == 1
    first = (out / MANIFEST_NAME).read_text()
    state["reject"] = []

    def refused(*extra):
        with pytest.raises(SystemExit) as exit_info:
            main([*argv, "--resume", *extra])
        assert exit_info.value.code == 2
        assert (out / MANIFEST_NAME).read_text() == first
        return capsys.readouterr().err

    state["version"] = "0.9.1"
    assert "records GROBID 0.9.0, but the server runs 0.9.1" in refused()
    state["version"] = "0.9.0"
    assert "records the image g:0.9.0, not g:0.9.1" in refused("--grobid-image", "g:0.9.1")
    edited = json.loads(first)
    edited["parameters"] = {**GROBID_PARAMETERS, "consolidateCitations": "1"}
    (out / MANIFEST_NAME).write_text(json.dumps(edited))
    first = (out / MANIFEST_NAME).read_text()
    assert "other GROBID parameters" in refused()

    (out / MANIFEST_NAME).write_text(json.dumps({**edited, "parameters": GROBID_PARAMETERS}))
    assert main([*argv, "--resume"]) == 0
    resumed = json.loads((out / MANIFEST_NAME).read_text())
    assert resumed["ids"] == ["a", "b"] and resumed["counts"]["ok"] == 2
    # The header still describes the run that started it.
    assert resumed["started_at"] == edited["started_at"]
    assert resumed["grobid"]["image"] == "g:0.9.0" and len(resumed["resumed_at"]) == 1


def test_cli_resume_refuses_an_image_the_first_run_did_not_name(
    pdfs, tmp_path, monkeypatch, capsys
):
    _mock_clients(monkeypatch, _grobid_server({"version": "0.9.1", "reject": ["b.pdf"]}))
    out = tmp_path / "tei"
    argv = ["--grobid-url", "http://grobid.test", "--pdf-dir", str(pdfs), "--out", str(out)]
    assert main(argv) == 1
    first = (out / MANIFEST_NAME).read_text()
    with pytest.raises(SystemExit) as exit_info:
        main([*argv, "--resume", "--grobid-image", "g:0.9.1"])
    assert exit_info.value.code == 2
    assert "records no image, not g:0.9.1" in capsys.readouterr().err
    assert (out / MANIFEST_NAME).read_text() == first


def test_cli_resume_refuses_another_paper_set(pdfs, tmp_path, monkeypatch, capsys):
    _mock_clients(monkeypatch, _grobid_server({"version": "0.9.1", "reject": ["a.pdf"]}))
    out = tmp_path / "tei"
    argv = ["--grobid-url", "http://grobid.test", "--pdf-dir", str(pdfs), "--out", str(out)]
    assert main([*argv, "--ids-file", str(_ids(tmp_path, "a"))]) == 1
    first = (out / MANIFEST_NAME).read_text()

    def refused(*extra):
        with pytest.raises(SystemExit) as exit_info:
            main([*argv, "--resume", *extra])
        assert exit_info.value.code == 2
        assert (out / MANIFEST_NAME).read_text() == first
        return capsys.readouterr().err

    # Without the --ids-file, every PDF in --pdf-dir would join the run.
    assert "lists 1 paper and this run 2: 1 not in the manifest (b);" in refused()
    other = str(_ids(tmp_path, "b", "gone"))
    assert (
        "lists 1 paper and this run 2: 2 not in the manifest (b, gone); "
        "1 left out of this run (a);" in refused("--ids-file", other)
    )


def _ids(tmp_path, *lines, encoding="utf-8"):
    path = tmp_path / "ids.txt"
    path.write_text("\n".join(lines) + "\n", encoding=encoding)
    return path


def test_cli_ids_file_skips_comment_lines(pdfs, tmp_path, monkeypatch):
    _mock_clients(monkeypatch, _grobid_server({"version": "0.9.1"}))
    ids = _ids(tmp_path, "a", "  # an indented comment", "#b", "")
    base = ["--grobid-url", "http://grobid.test", "--pdf-dir", str(pdfs)]
    assert main([*base, "--ids-file", str(ids), "--out", str(tmp_path / "t1")]) == 0
    assert json.loads((tmp_path / "t1" / MANIFEST_NAME).read_text())["ids"] == ["a"]


def test_cli_ids_file_ignores_a_byte_order_mark(pdfs, tmp_path, monkeypatch):
    _mock_clients(monkeypatch, _grobid_server({"version": "0.9.1"}))
    ids = _ids(tmp_path, "a", "b", encoding="utf-8-sig")
    out = tmp_path / "tei"
    argv = ["--grobid-url", "http://grobid.test", "--pdf-dir", str(pdfs), "--out", str(out)]
    assert main([*argv, "--ids-file", str(ids)]) == 0
    manifest = json.loads((out / MANIFEST_NAME).read_text())
    assert manifest["ids"] == ["a", "b"] and manifest["counts"]["ok"] == 2


def test_cli_duplicate_pdf_stems_are_a_usage_error(pdfs, tmp_path, monkeypatch, capsys):
    if (pdfs / "A.PDF").exists():
        pytest.skip("case-insensitive filesystem: a.pdf and a.PDF are one file")
    _mock_clients(monkeypatch, _grobid_server({"version": "0.9.1"}))
    (pdfs / "a.PDF").write_bytes(b"%PDF-1.7 synthetic a, again")
    argv = ["--grobid-url", "http://grobid.test", "--pdf-dir", str(pdfs)]
    with pytest.raises(SystemExit) as exit_info:
        main([*argv, "--out", str(tmp_path / "t2")])
    assert exit_info.value.code == 2
    assert "two PDFs share the paper id 'a'" in capsys.readouterr().err


def _usage_error(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2
    return capsys.readouterr().err


def test_cli_missing_pdf_dir_or_ids_file_is_a_usage_error(pdfs, tmp_path, monkeypatch, capsys):
    _mock_clients(monkeypatch, _grobid_server({"version": "0.9.1"}))
    base = ["--grobid-url", "http://grobid.test", "--out", str(tmp_path / "t")]
    missing = str(tmp_path / "missing")
    assert "is not a directory" in _usage_error([*base, "--pdf-dir", missing], capsys)
    assert "is not a directory" in _usage_error([*base, "--pdf-dir", str(pdfs / "a.pdf")], capsys)
    with_pdfs = [*base, "--pdf-dir", str(pdfs)]
    assert "cannot read --ids-file" in _usage_error([*with_pdfs, "--ids-file", missing], capsys)
    latin1 = tmp_path / "latin1.txt"
    latin1.write_bytes("caf\xe9\n".encode("latin-1"))
    assert "cannot read --ids-file" in _usage_error([*with_pdfs, "--ids-file", str(latin1)], capsys)
    assert not (tmp_path / "t").exists()


def test_cli_unreadable_pdf_dir_is_a_usage_error(tmp_path, monkeypatch, capsys):
    _mock_clients(monkeypatch, _grobid_server({"version": "0.9.1"}))
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        try:
            list(locked.iterdir())
        except PermissionError:
            pass
        else:
            pytest.skip("this filesystem or user can list a directory without permissions")
        argv = ["--grobid-url", "http://grobid.test", "--out", str(tmp_path / "t")]
        err = _usage_error([*argv, "--pdf-dir", str(locked)], capsys)
        assert "cannot read --pdf-dir" in err
    finally:
        locked.chmod(0o700)


def test_cli_run_records_version_parameters_and_image(pdfs, tmp_path, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, text="0.9.1")
        return httpx.Response(200, content=TEI if request.method == "POST" else b"true")

    _mock_clients(monkeypatch, handler)
    out = tmp_path / "tei"
    argv = ["--grobid-url", "http://grobid.test/", "--pdf-dir", str(pdfs), "--out", str(out)]
    assert main([*argv, "--grobid-image", "grobid/grobid:0.9.1-full"]) == 0
    manifest = json.loads((out / MANIFEST_NAME).read_text())
    assert manifest["grobid"]["version"] == "0.9.1"
    assert manifest["grobid"]["image"] == "grobid/grobid:0.9.1-full"
    assert manifest["parameters"] == GROBID_PARAMETERS
    assert manifest["client"] == {"workers": 4, "timeout_seconds": 600.0, "attempts": 4}
    assert manifest["counts"] == {"ok": 2, "failed": 0, "pending": 0}
    # A second run into the same directory must be an explicit resume.
    with pytest.raises(SystemExit):
        main(argv)
    assert main([*argv, "--resume"]) == 0


def test_cli_reports_an_unreachable_server(pdfs, tmp_path, monkeypatch, capsys):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    _mock_clients(monkeypatch, handler)
    argv = [
        "--grobid-url",
        "http://grobid.test",
        "--pdf-dir",
        str(pdfs),
        "--out",
        str(tmp_path / "t"),
    ]
    assert main(argv) == 2
    assert "not reachable" in capsys.readouterr().err

"""MCP sweep fixes: error detail, save_paper guards (wizard-mcp-demo-9/-18).

Drives the tool functions through the MCP in-memory client — the same path
a real stdio client exercises. ``chew_paper``/``chew_url`` run against a
monkeypatched ``Chewer.achew_file``; ``save_paper`` runs against the
``inspect_full_export.json`` fixture.
"""

from __future__ import annotations

import contextlib
import os
import stat
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client as client_session  # noqa: E402

import bibr.api  # noqa: E402
from bibr.mcp_server import build_server  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "inspect_full_export.json"


def _payload(result):
    assert not result.is_error, [c.text for c in result.content]
    payload = result.structured_content
    assert payload is not None
    return payload["result"] if set(payload) == {"result"} else payload


def _error_text(result) -> str:
    assert result.is_error
    return result.content[0].text


async def test_chew_paper_reports_non_bibr_failure_detail(monkeypatch, tmp_path):
    async def failing_achew_file(self, path, *, paper_id=None, progress=None):
        raise ImportError("No module named 'torch'")

    monkeypatch.setattr(bibr.api.Chewer, "achew_file", failing_achew_file)
    paper = tmp_path / "paper.pdf"
    paper.write_bytes(b"%PDF-1.4 stub")

    server = build_server(allowed_dirs=[tmp_path])
    async with client_session(server) as client:
        text = _error_text(await client.call_tool("chew_paper", {"path": str(paper)}))
        assert "extraction failed for paper.pdf" in text
        assert "ImportError" in text
        assert "torch" in text


async def test_chew_paper_error_scrubs_secrets(monkeypatch, tmp_path):
    async def leaking_achew_file(self, path, *, paper_id=None, progress=None):
        raise RuntimeError(
            "request failed for https://api.example.com/v1?key=secret-token-value "
            "with Bearer sk-test-key-placeholder-abcdef"
        )

    monkeypatch.setattr(bibr.api.Chewer, "achew_file", leaking_achew_file)
    paper = tmp_path / "paper.pdf"
    paper.write_bytes(b"%PDF-1.4 stub")

    server = build_server(allowed_dirs=[tmp_path])
    async with client_session(server) as client:
        text = _error_text(await client.call_tool("chew_paper", {"path": str(paper)}))
        assert "RuntimeError" in text
        assert "secret-token-value" not in text
        assert "sk-test-key-placeholder-abcdef" not in text
        assert "***" in text
        # Only the file name travels with the error, never the full path.
        assert str(tmp_path) not in text


async def test_chew_url_reports_non_bibr_failure_without_url(monkeypatch):
    import bibr.utils.safe_fetch as safe_fetch

    async def fake_fetch(url, *, max_size, allowed_hosts=None, **kwargs):
        return safe_fetch.FetchedFile(
            content=b"%PDF-1.4 stub",
            filename="1234.5678.pdf",
            content_type="application/pdf",
            final_url=url,
        )

    async def failing_achew_file(self, path, *, paper_id=None, progress=None):
        raise KeyError("stage bug")

    monkeypatch.setattr(safe_fetch, "fetch_url_safely", fake_fetch)
    monkeypatch.setattr(bibr.api.Chewer, "achew_file", failing_achew_file)

    server = build_server()
    async with client_session(server) as client:
        text = _error_text(
            await client.call_tool("chew_url", {"url": "https://arxiv.org/pdf/1234.5678"})
        )
        assert "KeyError" in text
        assert "1234.5678.pdf" in text
        assert "https://arxiv.org/pdf/1234.5678" not in text


async def test_chew_url_bibr_error_reports_filename_without_url(monkeypatch):
    import bibr.utils.safe_fetch as safe_fetch
    from bibr.exceptions import BibrError

    async def fake_fetch(url, *, max_size, allowed_hosts=None, **kwargs):
        return safe_fetch.FetchedFile(
            content=b"%PDF-1.4 stub",
            filename="1234.5678.pdf",
            content_type="application/pdf",
            final_url=url,
        )

    async def failing_achew_file(self, path, *, paper_id=None, progress=None):
        # Credentials leak into error text through request URLs, which is the
        # form scrub_secrets masks.
        raise BibrError("lookup failed for https://api.example.org/v1?key=secret-token-value")

    monkeypatch.setattr(safe_fetch, "fetch_url_safely", fake_fetch)
    monkeypatch.setattr(bibr.api.Chewer, "achew_file", failing_achew_file)

    server = build_server()
    async with client_session(server) as client:
        text = _error_text(
            await client.call_tool("chew_url", {"url": "https://arxiv.org/pdf/1234.5678"})
        )
        assert "extraction failed for 1234.5678.pdf" in text
        assert "https://arxiv.org/pdf/1234.5678" not in text
        assert "secret-token-value" not in text


async def test_save_paper_requires_json_and_refuses_overwrite(tmp_path):
    server = build_server(allowed_dirs=[tmp_path, FIXTURE.parent])
    async with client_session(server) as client:
        summary = _payload(await client.call_tool("load_paper", {"path": str(FIXTURE)}))
        pid = summary["paper_id"]

        text = _error_text(
            await client.call_tool(
                "save_paper", {"paper_id": pid, "path": str(tmp_path / "export.txt")}
            )
        )
        assert ".json" in text
        assert not (tmp_path / "export.txt").exists()

        target = tmp_path / "export.json"
        saved = _payload(
            await client.call_tool("save_paper", {"paper_id": pid, "path": str(target)})
        )
        assert saved["path"] == str(target)
        first = target.read_bytes()

        text = _error_text(
            await client.call_tool("save_paper", {"paper_id": pid, "path": str(target)})
        )
        assert "overwrite" in text
        assert target.read_bytes() == first

        saved = _payload(
            await client.call_tool(
                "save_paper", {"paper_id": pid, "path": str(target), "overwrite": True}
            )
        )
        assert saved["path"] == str(target)


@pytest.mark.parametrize("rel", [".mcp.json", ".claude/settings.json", "sub/.hidden/x.json"])
def test_write_file_refuses_hidden_targets_without_creating_directories(tmp_path, rel):
    from mcp.server.mcpserver.exceptions import ToolError

    from bibr.mcp_server import _write_file

    root = tmp_path.resolve()
    with pytest.raises(ToolError, match="hidden"):
        _write_file(root / rel, (root,), "{}", overwrite=False)
    assert list(root.iterdir()) == []


def test_write_file_allows_visible_paths_and_roots_inside_dot_directories(tmp_path):
    from bibr.mcp_server import _write_file

    root = tmp_path.resolve()
    assert _write_file(root / "out" / "paper.json", (root,), "{}", overwrite=False) == 2
    dot_root = root / ".cache" / "work"
    dot_root.mkdir(parents=True)
    assert _write_file(dot_root / "paper.json", (dot_root,), "{}", overwrite=False) == 2


@contextlib.contextmanager
def _files_stop_at(size: int):
    """No file can grow past size bytes, as on a disk that runs full."""
    resource = pytest.importorskip("resource")
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


def test_write_file_keeps_the_old_file_when_the_disk_runs_full(tmp_path):
    """The old export was cut to nothing before the new one was known to fit."""
    from bibr.mcp_server import _write_file

    root = tmp_path.resolve()
    target = root / "paper.json"
    target.write_text("the old export")
    with _files_stop_at(1000), pytest.raises(OSError):
        _write_file(target, (root,), "x" * 100_000, overwrite=True)
    assert target.read_text() == "the old export"
    assert [p.name for p in root.iterdir()] == ["paper.json"]


def test_write_file_leaves_no_part_of_a_new_file_behind(tmp_path):
    """A part file made the next try fail with "refusing to overwrite"."""
    from bibr.mcp_server import _write_file

    root = tmp_path.resolve()
    target = root / "paper.json"
    with _files_stop_at(1000), pytest.raises(OSError):
        _write_file(target, (root,), "x" * 100_000, overwrite=False)
    assert list(root.iterdir()) == []
    assert _write_file(target, (root,), "{}", overwrite=False) == 2


@pytest.mark.parametrize("overwrite", [False, True])
def test_write_file_cleans_up_after_a_text_it_cannot_encode(tmp_path, overwrite):
    from bibr.mcp_server import _write_file

    root = tmp_path.resolve()
    target = root / "paper.json"
    if overwrite:
        target.write_text("the old export")
    with pytest.raises(UnicodeEncodeError):
        _write_file(target, (root,), "half an emoji: \ud83d", overwrite=overwrite)
    assert [p.read_text() for p in root.iterdir()] == ["the old export"] * overwrite


@pytest.mark.skipif(os.name == "nt", reason="POSIX file rights")
def test_write_file_keeps_the_rights_of_the_file_it_replaces(tmp_path):
    from bibr.mcp_server import _write_file

    root = tmp_path.resolve()
    target = root / ("p" * 250 + ".json")  # as long as a name may be
    target.write_text("old")
    target.chmod(0o664)
    assert _write_file(target, (root,), "new\r\n", overwrite=True, newline="") == 5
    assert target.read_bytes() == b"new\r\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o664
    assert len(list(root.iterdir())) == 1


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs file rights that count")
def test_write_file_overwrites_in_a_folder_that_takes_no_new_file(tmp_path):
    """Rights on the file are enough to overwrite it."""
    from bibr.mcp_server import _write_file

    root = tmp_path.resolve()
    target = root / "paper.json"
    target.write_text("the old export")
    root.chmod(0o555)
    try:
        assert _write_file(target, (root,), "{}", overwrite=True) == 2
    finally:
        root.chmod(0o755)
    assert target.read_text() == "{}"


def test_write_file_overwrites_every_name_of_a_file(tmp_path):
    """A replaced file would leave the old text under its other names (hard links)."""
    from bibr.mcp_server import _write_file

    root = tmp_path.resolve()
    target = root / "paper.json"
    target.write_text("the old export")
    os.link(target, root / "other.json")
    assert _write_file(target, (root,), "{}", overwrite=True) == 2
    assert (root / "other.json").read_text() == "{}"


def test_write_file_takes_a_file_that_appears_while_it_writes(tmp_path, monkeypatch):
    """Two saves to one new path at the same moment: with overwrite=True both succeed."""
    from bibr import mcp_server

    root = tmp_path.resolve()
    target = root / "paper.json"
    replace = os.replace

    def replace_later(part, path):
        target.write_text("the other save")
        replace(part, path)

    monkeypatch.setattr(mcp_server.os, "replace", replace_later)
    assert mcp_server._write_file(target, (root,), "{}", overwrite=True) == 2
    assert target.read_text() == "{}"
    assert [p.name for p in root.iterdir()] == ["paper.json"]


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs file rights that count")
def test_write_file_still_refuses_a_write_protected_file(tmp_path):
    """Replacing needs rights on the folder only; the file's own must still count."""
    from bibr.mcp_server import _write_file

    root = tmp_path.resolve()
    target = root / "paper.json"
    target.write_text("keep")
    target.chmod(0o444)
    with pytest.raises(PermissionError):
        _write_file(target, (root,), "{}", overwrite=True)
    assert target.read_text() == "keep"


def test_write_file_still_refuses_a_link(tmp_path):
    from mcp.server.mcpserver.exceptions import ToolError

    from bibr.mcp_server import _write_file

    root = tmp_path.resolve()
    (root / "other.json").write_text("keep")
    link = root / "paper.json"
    link.symlink_to(root / "other.json")
    with pytest.raises(ToolError, match="symbolic link"):
        _write_file(link, (root,), "{}", overwrite=True)
    assert link.is_symlink()
    assert (root / "other.json").read_text() == "keep"

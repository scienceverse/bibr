"""Unit tests for ``scripts/mcp_smoke.py``."""

from __future__ import annotations

import importlib.util
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "mcp_smoke.py"


def _load_smoke_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mcp_smoke", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tool_result(payload: object, *, is_error: bool = False) -> SimpleNamespace:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(is_error=is_error, content=[SimpleNamespace(text=text)])


def _install_fake_mcp(monkeypatch, responses: dict[str, SimpleNamespace]) -> None:
    class _FakeHttpClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

    class _FakeSession:
        def __init__(self, _read, _write):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def initialize(self):
            return SimpleNamespace(server_info=SimpleNamespace(name="bibr", version="0.10.0"))

        async def list_tools(self):
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(name="chew_paper"),
                    SimpleNamespace(name="get_metadata"),
                    SimpleNamespace(name="get_references"),
                ]
            )

        async def call_tool(self, name: str, _args: dict):
            return responses[name]

    @asynccontextmanager
    async def _fake_streamable_http_client(_url, **_kwargs):
        yield object(), object()

    httpx2_mod = ModuleType("httpx2")
    httpx2_mod.AsyncClient = _FakeHttpClient  # type: ignore[attr-defined]
    mcp_mod = ModuleType("mcp")
    mcp_mod.ClientSession = _FakeSession  # type: ignore[attr-defined]
    mcp_client_mod = ModuleType("mcp.client")
    mcp_http_mod = ModuleType("mcp.client.streamable_http")
    mcp_http_mod.streamable_http_client = _fake_streamable_http_client  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "httpx2", httpx2_mod)
    monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
    monkeypatch.setitem(sys.modules, "mcp.client", mcp_client_mod)
    monkeypatch.setitem(sys.modules, "mcp.client.streamable_http", mcp_http_mod)


@pytest.mark.parametrize("failing_tool", ["get_metadata", "get_references"])
async def test_mcp_smoke_fails_when_readback_tool_returns_error(
    monkeypatch, tmp_path, capsys, failing_tool
):
    mod = _load_smoke_module()
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    responses = {
        "chew_paper": _tool_result({"paper_id": "p1"}),
        "get_metadata": _tool_result({"paper_id": "p1", "metadata": {"title": "T"}, "authors": []}),
        "get_references": _tool_result(
            {"paper_id": "p1", "total": 0, "offset": 0, "returned": 0, "references": []}
        ),
    }
    responses[failing_tool] = _tool_result("upstream failure", is_error=True)
    _install_fake_mcp(monkeypatch, responses)

    rc = await mod.run("http://127.0.0.1:8000/mcp", "", pdf, "ref-llm", 30.0)

    assert rc == 1
    assert f"FAIL: {failing_tool} error" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("bad_tool", "bad_payload"),
    [
        ("get_metadata", {}),
        ("get_metadata", {"error": "Store unavailable"}),
        ("get_metadata", {"paper_id": "wrong", "metadata": {}, "authors": []}),
        ("get_references", {}),
        ("get_references", {"error": "Store unavailable"}),
        ("get_references", {"paper_id": "wrong", "total": 0, "references": []}),
    ],
)
async def test_mcp_smoke_rejects_malformed_or_mismatched_readback_payloads(
    monkeypatch, tmp_path, capsys, bad_tool, bad_payload
):
    mod = _load_smoke_module()
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    responses = {
        "chew_paper": _tool_result({"paper_id": "p1"}),
        "get_metadata": _tool_result({"paper_id": "p1", "metadata": {"title": "T"}, "authors": []}),
        "get_references": _tool_result(
            {"paper_id": "p1", "total": 0, "offset": 0, "returned": 0, "references": []}
        ),
    }
    responses[bad_tool] = _tool_result(bad_payload, is_error=False)
    _install_fake_mcp(monkeypatch, responses)

    rc = await mod.run("http://127.0.0.1:8000/mcp", "", pdf, "ref-llm", 30.0)

    assert rc == 1
    assert f"FAIL: unexpected {bad_tool} payload" in capsys.readouterr().err


async def test_mcp_smoke_succeeds_when_all_tools_succeed(monkeypatch, tmp_path):
    mod = _load_smoke_module()
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    _install_fake_mcp(
        monkeypatch,
        {
            "chew_paper": _tool_result({"paper_id": "p1"}),
            "get_metadata": _tool_result(
                {"paper_id": "p1", "metadata": {"title": "T", "doi": None}, "authors": []}
            ),
            "get_references": _tool_result(
                {
                    "paper_id": "p1",
                    "total": 1,
                    "offset": 0,
                    "returned": 1,
                    "references": [{"title": "R"}],
                }
            ),
        },
    )

    rc = await mod.run("http://127.0.0.1:8000/mcp", "", pdf, "ref-llm", 30.0)
    assert rc == 0


def test_mcp_smoke_cli_accepts_ref_llm(monkeypatch, tmp_path):
    mod = _load_smoke_module()
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    seen: list[str | None] = []

    async def _fake_run(_url, _token, _chew, refs, _timeout):
        seen.append(refs)
        return 0

    monkeypatch.setattr(mod, "run", _fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mcp_smoke.py",
            "--url",
            "http://127.0.0.1:8000/mcp",
            "--chew",
            str(pdf),
            "--refs",
            "ref-llm",
        ],
    )

    assert mod.main() == 0
    assert seen == ["ref-llm"]

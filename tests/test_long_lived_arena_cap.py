"""The demo and the MCP server cap malloc arenas at start; a library call never does."""

from __future__ import annotations

import argparse
import asyncio
import sys
from unittest.mock import MagicMock

import pytest

from bibr.config import GlobalSettings
from bibr.pipeline.context import RunConfig
from bibr.pipeline.pipeline import Pipeline
from bibr.utils import heap


@pytest.fixture
def caps(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(heap, "limit_arenas_for_batch", lambda settings=None: calls.append("cap"))
    return calls


def test_the_mcp_command_caps_the_arenas_before_it_builds_the_server(caps, monkeypatch):
    pytest.importorskip("mcp")
    import bibr.mcp_server

    class _Server:
        def run(self, transport):
            caps.append("run")

    def build(**_kwargs):
        caps.append("build")
        return _Server()

    monkeypatch.setattr(bibr.mcp_server, "build_server", build)
    bibr.mcp_server.run_mcp(argparse.Namespace())

    assert caps == ["cap", "build", "run"]


def test_the_demo_command_caps_the_arenas_before_it_builds_the_page(caps, monkeypatch):
    pytest.importorskip("gradio")
    import bibr.demo.local_app as local_app
    import bibr.demo.server as server

    class _Demo:
        def launch(self, **kwargs):
            caps.append("launch")

    def build(**_kwargs):
        caps.append("build")
        return _Demo()

    monkeypatch.setattr(local_app, "create_local_demo", build)
    monkeypatch.setattr(sys, "argv", ["bibr demo", "--port", "7999", "--no-browser"])
    server.main()

    assert caps == ["cap", "build", "launch"]


def test_a_single_paper_library_call_never_caps_the_arenas(caps):
    class _Export:
        name = "export"

        async def run(self, ctx):
            for fs in ctx.file_states:
                fs.result_json = {}

    pipeline = Pipeline(
        stages=[_Export()], resources=MagicMock(), config=RunConfig(), settings=GlobalSettings()
    )

    asyncio.run(pipeline.process_file("a.pdf"))

    assert caps == []

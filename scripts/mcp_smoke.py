#!/usr/bin/env python3
"""Smoke-test a remote bibr MCP endpoint (``bibr serve`` with ``MCP_ENABLED=true``).

Performs the streamable-HTTP handshake, lists the tools, and — when ``--chew``
names a file — uploads it through ``chew_paper`` and reads back
``get_metadata`` + the first page of ``get_references``, printing compact
summaries. Exit status is non-zero on any failure, so it doubles as a
readiness gate for scripted deployments.

    uv run python scripts/mcp_smoke.py --url http://127.0.0.1:8000/mcp \
        --token "$AUTH_API_KEY" --chew tests/fixtures/native_text_sample.pdf

Needs the ``mcp`` extra (``uv sync --extra mcp``).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path


def _text(result) -> str:
    """Concatenate the text blocks of a CallToolResult."""
    return "\n".join(getattr(c, "text", "") for c in result.content if getattr(c, "text", None))


def _parse(result) -> dict | list | str:
    raw = _text(result)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


async def run(url: str, token: str, chew: Path | None, refs: str | None, timeout: float) -> int:
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with (
        httpx2.AsyncClient(headers=headers, timeout=timeout) as http_client,
        streamable_http_client(url, http_client=http_client) as (read, write),
        ClientSession(read, write) as session,
    ):
        init = await session.initialize()
        print(f"server    : {init.server_info.name} {init.server_info.version}")
        tools = await session.list_tools()
        names = sorted(t.name for t in tools.tools)
        print(f"tools ({len(names)}): {', '.join(names)}")
        missing = {"chew_paper", "get_metadata", "get_references"} - set(names)
        if missing:
            print(f"FAIL: missing tools {sorted(missing)}", file=sys.stderr)
            return 1
        if chew is None:
            return 0

        data = chew.read_bytes()
        args: dict = {"filename": chew.name, "content_base64": base64.b64encode(data).decode()}
        if refs:
            args["refs"] = refs
        print(f"chew_paper: {chew.name} ({len(data)} bytes) ...", flush=True)
        t0 = time.monotonic()
        res = await session.call_tool("chew_paper", args)
        elapsed = time.monotonic() - t0
        if res.is_error:
            print(
                f"FAIL: chew_paper error after {elapsed:.0f}s: {_text(res)[:600]}",
                file=sys.stderr,
            )
            return 1
        summary = _parse(res)
        if not isinstance(summary, dict) or "paper_id" not in summary:
            print(f"FAIL: unexpected chew_paper payload: {str(summary)[:400]}", file=sys.stderr)
            return 1
        paper_id = summary["paper_id"]
        print(f"chewed    : paper_id={paper_id} in {elapsed:.0f}s")
        print(f"summary   : {json.dumps(summary)[:500]}")

        meta_res = await session.call_tool("get_metadata", {"paper_id": paper_id})
        if meta_res.is_error:
            print(f"FAIL: get_metadata error: {_text(meta_res)[:600]}", file=sys.stderr)
            return 1
        meta = _parse(meta_res)
        if (
            not isinstance(meta, dict)
            or meta.get("paper_id") != paper_id
            or "metadata" not in meta
            or "authors" not in meta
            or (meta["metadata"] is not None and not isinstance(meta["metadata"], dict))
            or (meta["authors"] is not None and not isinstance(meta["authors"], list))
        ):
            print(f"FAIL: unexpected get_metadata payload: {str(meta)[:400]}", file=sys.stderr)
            return 1
        info = meta["metadata"] or {}
        print(f"title     : {str(info.get('title'))[:100]}")
        print(f"doi       : {info.get('doi')}")
        print(f"authors   : {len(meta['authors'] or [])}")

        bib_res = await session.call_tool("get_references", {"paper_id": paper_id, "limit": 5})
        if bib_res.is_error:
            print(f"FAIL: get_references error: {_text(bib_res)[:600]}", file=sys.stderr)
            return 1
        bib = _parse(bib_res)
        if (
            not isinstance(bib, dict)
            or bib.get("paper_id") != paper_id
            or not isinstance(bib.get("total"), int)
            or not isinstance(bib.get("references"), list)
        ):
            print(f"FAIL: unexpected get_references payload: {str(bib)[:400]}", file=sys.stderr)
            return 1
        print(f"references: total={bib['total']} first={json.dumps(bib['references'][:1])[:300]}")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True, help="MCP endpoint, e.g. http://127.0.0.1:8000/mcp")
    ap.add_argument("--token", default="", help="bearer token (AUTH_API_KEY of the serve)")
    ap.add_argument("--chew", type=Path, help="PDF/DOCX to upload through chew_paper")
    ap.add_argument(
        "--refs", choices=["ner", "llm", "llm-chunked", "ref-llm", "off"], help="refs option"
    )
    ap.add_argument("--timeout", type=float, default=900.0, help="per-request HTTP timeout (s)")
    args = ap.parse_args()
    if args.chew is not None and not args.chew.is_file():
        print(f"no such file: {args.chew}", file=sys.stderr)
        return 2
    try:
        return asyncio.run(run(args.url, args.token, args.chew, args.refs, args.timeout))
    except Exception as exc:  # noqa: BLE001 - a smoke test reports, it does not raise
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

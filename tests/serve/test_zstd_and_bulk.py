"""Tests for Zstd compression, PreEncodedJson IPC, BZ1 cache envelope,
RemoteExecutor Zstd + bulk status polling, and serve Zstd/projection/bulk routes."""

from __future__ import annotations

import gzip
import json
import multiprocessing
from unittest.mock import MagicMock

import httpx
import pytest

from bibr.batch.remote import RemoteExecutor, RemoteOptions
from bibr.export.json_export import _export_paper_payload
from bibr.serve.worker import _IPC_ZSTD_MIN_BYTES, PreEncodedJson
from bibr.utils.compression import (
    is_zstd,
    negotiate_encoding,
    zstd_compress,
    zstd_decompress,
)
from tests.export.conftest import _demo_paper

# --- compression utilities ---------------------------------------------------


def test_zstd_roundtrip_and_magic_bytes():
    raw = (b'{"text": "scientific extraction payload"} ' * 100).strip()
    z = zstd_compress(raw, level=3)
    g = gzip.compress(raw)
    assert is_zstd(z)
    assert not is_zstd(g)
    assert not is_zstd(raw)
    assert len(z) < len(raw) // 5
    assert zstd_decompress(z) == raw


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("", None),
        ("identity", None),
        ("gzip, deflate, br", "gzip"),
        ("gzip, deflate, br, zstd", "zstd"),
        ("zstd, gzip", "zstd"),
        ("zstd;q=0.5, gzip;q=0.9", "gzip"),
        ("zstd;q=0, gzip", "gzip"),
        ("zstd;q=0, gzip;q=0", None),
        ("*", "zstd"),
        ("br, *;q=0.5", "zstd"),
        ("zstd;q=bad, gzip;q=0.8", "gzip"),
    ],
)
def test_negotiate_encoding_preference_and_q_values(header, expected):
    assert negotiate_encoding(header) == expected


# --- PreEncodedJson lazy conversion & IPC ------------------------------------


def test_pre_encoded_json_lazy_raw_and_zstd():
    raw = json.dumps({"rows": list(range(500))}).encode("utf-8")
    assert len(raw) >= _IPC_ZSTD_MIN_BYTES

    from_raw = PreEncodedJson(raw)
    assert from_raw.raw_size == len(raw)
    assert from_raw.zstd is None
    z = from_raw.zstd_bytes()
    assert is_zstd(z) and zstd_decompress(z) == raw
    assert from_raw.zstd == z

    from_zstd = PreEncodedJson(zstd=z, raw_size=len(raw))
    assert from_zstd._data is None
    assert from_zstd.raw_size == len(raw)
    assert from_zstd.zstd == z
    assert from_zstd.data == raw

    with pytest.raises(ValueError, match="requires data or zstd"):
        PreEncodedJson()


async def test_worker_pipe_uses_ok_zstd_for_large_payloads():
    """Verify the worker IPC reply framing compresses large payloads via ok_zstd."""
    pytest.importorskip("fastapi")
    import asyncio
    import time

    from bibr.serve.worker import _serve

    class _DummyApi:
        def decode_request(self, desc):
            return desc

        def predict(self, req):
            if isinstance(req, dict):
                return {k: v for k, v in req.items() if k != "_release_content"}
            return req

        def encode_response(self, res):
            return res

    req_r, req_w = multiprocessing.Pipe(duplex=False)
    rep_r, rep_w = multiprocessing.Pipe(duplex=False)
    task = asyncio.create_task(_serve(_DummyApi(), req_r, rep_w, 60.0))
    try:
        big_dict = {"payload": "x" * 2500}
        req_w.send(("request", "u1", time.monotonic(), big_dict))
        uid, ans = await asyncio.to_thread(rep_r.recv)
        assert uid == "u1"
        assert ans[0] == "ok_zstd"
        assert is_zstd(ans[1])
        assert json.loads(zstd_decompress(ans[1])) == big_dict
        assert ans[2] == len(zstd_decompress(ans[1]))

        small_dict = {"ok": True}
        req_w.send(("request", "u2", time.monotonic(), small_dict))
        uid2, ans2 = await asyncio.to_thread(rep_r.recv)
        assert uid2 == "u2"
        assert ans2[0] == "ok_json"
        assert json.loads(ans2[1]) == small_dict

        # Pre-compressed PreEncodedJson passes straight through without decompressing.
        zbytes = zstd_compress(json.dumps(big_dict).encode("utf-8"))
        req_w.send(("request", "u3", time.monotonic(), PreEncodedJson(zstd=zbytes, raw_size=2515)))
        uid3, ans3 = await asyncio.to_thread(rep_r.recv)
        assert uid3 == "u3"
        assert ans3 == ("ok_zstd", zbytes, 2515)
    finally:
        req_w.send(("stop",))
        await asyncio.wait_for(task, timeout=5.0)
        req_r.close()
        req_w.close()
        rep_r.close()
        rep_w.close()


# --- BZ1 cache envelope & diagnostics cache key ------------------------------


async def test_bz1_cache_envelope_zero_parse_worker_hit_and_filename_rewrite():
    pytest.importorskip("fastapi")
    from bibr.config import GlobalSettings
    from bibr.serve.deployments.pipeline import BibrPipelineAPI

    api = BibrPipelineAPI.__new__(BibrPipelineAPI)
    api._cache = MagicMock()
    api._settings = GlobalSettings()

    payload = _export_paper_payload(_demo_paper(with_refs=True))
    payload["source"]["file_name"] = "orig.pdf"
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    zbytes = zstd_compress(raw, level=3)
    header = json.dumps(["orig.pdf", len(raw)], separators=(",", ":")).encode("utf-8")
    envelope = b"".join((b"BZ1\n", header, b"\n", zbytes))

    # 1. Worker path (allow_raw_hit=True) with matching filename: zero decompress!
    hit = await api._decode_cached_response(
        "k",
        envelope,
        file_hash="deadbeef",
        filename="orig.pdf",
        started_at=0.0,
        allow_raw_hit=True,
    )
    assert hit is not None
    assert hit["success"] is True
    assert hit["paper_json"] is None
    assert hit["_encoded_zstd"] == zbytes
    assert hit["_encoded_size"] == len(raw)

    # 2. Direct Python caller (allow_raw_hit=False): returns decoded dict.
    hit_dict = await api._decode_cached_response(
        "k",
        envelope,
        file_hash="deadbeef",
        filename="orig.pdf",
        started_at=0.0,
        allow_raw_hit=False,
    )
    assert hit_dict is not None
    assert hit_dict["paper_json"] == payload

    # 3. Different filename rewrites source.file_name cleanly.
    hit_renamed = await api._decode_cached_response(
        "k",
        envelope,
        file_hash="deadbeef",
        filename="renamed.pdf",
        started_at=0.0,
        allow_raw_hit=True,
    )
    assert hit_renamed is not None
    assert hit_renamed["paper_json"]["source"]["file_name"] == "renamed.pdf"
    assert json.loads(zstd_decompress(hit_renamed["_encoded_zstd"]))["source"]["file_name"] == (
        "renamed.pdf"
    )

    # 4. Legacy gzip cache entry still decodes transparently.
    legacy_gz = gzip.compress(raw)
    hit_legacy = await api._decode_cached_response(
        "k",
        legacy_gz,
        file_hash="deadbeef",
        filename="orig.pdf",
        started_at=0.0,
        allow_raw_hit=False,
    )
    assert hit_legacy is not None
    assert hit_legacy["paper_json"] == payload


def test_cache_key_isolates_include_diagnostics():
    pytest.importorskip("fastapi")
    from bibr.serve.deployments.pipeline import BibrPipelineAPI

    k_default = BibrPipelineAPI._cache_key(
        "deadbeef",
        None,
        None,
        False,
        False,
        None,
        include_diagnostics=False,
    )
    k_diag = BibrPipelineAPI._cache_key(
        "deadbeef",
        None,
        None,
        False,
        False,
        None,
        include_diagnostics=True,
    )
    assert k_default != k_diag
    assert k_diag.endswith(":diag")


# --- RemoteExecutor Zstd & bulk poll_many ------------------------------------


async def test_remote_executor_zstd_negotiation_and_bulk_poll():
    payload = _export_paper_payload(_demo_paper(with_refs=False))
    raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    zbytes = zstd_compress(raw_bytes, level=3)
    seen_accept_encoding: list[str] = []
    seen_paths: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_accept_encoding.append(request.headers.get("accept-encoding", ""))
        seen_paths.append((request.method, request.url.path))
        if request.url.path == "/papers/jobs/status" and request.method == "POST":
            body = json.loads(request.content)
            jobs = {jid: {"job_id": jid, "status": "succeeded"} for jid in body["job_ids"]}
            return httpx.Response(
                200,
                content=zstd_compress(json.dumps({"jobs": jobs}).encode("utf-8")),
                headers={"content-type": "application/json", "content-encoding": "zstd"},
            )
        if request.url.path == "/papers/jobs/j1/result":
            return httpx.Response(
                200,
                content=zbytes,
                headers={"content-type": "application/json", "content-encoding": "zstd"},
            )
        return httpx.Response(404, json={"detail": "not found"})

    ex = RemoteExecutor(
        RemoteOptions(serve_url="http://serve", poll_interval=0.01),
        transport=httpx.MockTransport(handler),
    )
    async with ex.client() as client:
        statuses, missing = await ex.poll_many(client, ["j1", "j2"])
        assert missing == []
        assert statuses == {
            "j1": {"job_id": "j1", "status": "succeeded"},
            "j2": {"job_id": "j2", "status": "succeeded"},
        }
        resp = await client.get("/papers/jobs/j1/result")
        assert ex._decode_json(resp) == payload

    assert all("zstd" in hdr for hdr in seen_accept_encoding)
    assert ("POST", "/papers/jobs/status") in seen_paths


async def test_remote_executor_poll_many_falls_back_on_404():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/papers/jobs/status":
            return httpx.Response(404, json={"detail": "not found"})
        if request.url.path == "/papers/jobs/j1":
            return httpx.Response(200, json={"job_id": "j1", "status": "running"})
        if request.url.path == "/papers/jobs/j2":
            return httpx.Response(200, json={"job_id": "j2", "status": "succeeded"})
        return httpx.Response(404, json={"detail": "not found"})

    ex = RemoteExecutor(
        RemoteOptions(serve_url="http://serve"),
        transport=httpx.MockTransport(handler),
    )
    async with ex.client() as client:
        statuses, missing = await ex.poll_many(client, ["j1", "j2"])
    assert missing == []
    assert statuses == {
        "j1": {"job_id": "j1", "status": "running"},
        "j2": {"job_id": "j2", "status": "succeeded"},
    }


# --- FastAPI route tests (run when [serve] extra is installed) ---------------


async def test_serve_routes_zstd_projection_parquet_and_bulk():
    pytest.importorskip("fastapi")
    import io

    import pyarrow.parquet as pq
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from bibr.serve.jobs import MemoryJobStore, register_job_routes

    payload = _export_paper_payload(_demo_paper(with_refs=True))
    store = MemoryJobStore()
    j1 = await store.create(filename="a.pdf")
    j2 = await store.create(filename="b.pdf")
    await store.set_succeeded(j1.job_id, payload)
    await store.set_succeeded(j2.job_id, {**payload, "paper_id": "paper-2"})

    app = FastAPI()
    register_job_routes(app, store=store, upload_store=object(), tracker=object())
    with TestClient(app) as client:
        # 1. Accept-Encoding: zstd returns zero-recompress zstd response.
        r_zstd = client.get(
            f"/papers/jobs/{j1.job_id}/result",
            headers={"Accept-Encoding": "zstd, gzip"},
        )
        assert r_zstd.status_code == 200
        assert r_zstd.headers.get("content-encoding") == "zstd"
        assert json.loads(zstd_decompress(r_zstd.content)) == payload

        # 2. ?tables=metadata,bib projects only requested tables + envelope.
        r_proj = client.get(f"/papers/jobs/{j1.job_id}/result?tables=metadata,bib")
        assert r_proj.status_code == 200
        projected = r_proj.json()
        assert set(projected.keys()) == {"paper_id", "schema_version", "source", "metadata", "bib"}

        # 3. ?format=parquet returns nested Zstd Parquet.
        r_pq = client.get(f"/papers/jobs/{j1.job_id}/result?format=parquet")
        assert r_pq.status_code == 200
        assert r_pq.headers["content-type"] == "application/vnd.apache.parquet"
        tbl = pq.read_table(io.BytesIO(r_pq.content))
        assert tbl.num_rows == 1

        # 4. POST /papers/jobs/status returns both jobs in one call.
        r_st = client.post(
            "/papers/jobs/status", json={"job_ids": [j1.job_id, j2.job_id, "missing"]}
        )
        assert r_st.status_code == 200
        body_st = r_st.json()
        jobs_map = body_st["jobs"]
        assert jobs_map[j1.job_id]["status"] == "succeeded"
        assert jobs_map[j2.job_id]["status"] == "succeeded"
        assert "missing" not in jobs_map
        assert body_st["missing"] == ["missing"]

        # 5. POST /papers/jobs/results returns jsonl-zst bundle.
        r_bulk = client.post(
            "/papers/jobs/results",
            json={"job_ids": [j1.job_id, j2.job_id], "format": "jsonl-zst"},
        )
        assert r_bulk.status_code == 200
        lines = zstd_decompress(r_bulk.content).decode("utf-8").strip().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["paper_id"] == payload["paper_id"]
        assert json.loads(lines[1])["paper_id"] == "paper-2"


async def test_serve_routes_bibr_archive_opt_in(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES, GZipMiddleware

    from bibr.export.archive import (
        ARCHIVE_MIMETYPE,
        inspect_archive,
        is_bibr_archive,
        iter_archive,
        read_archive,
    )
    from bibr.serve.ingress import (
        ARCHIVE_MEDIA_TYPE,
        GZIP_COMPRESSLEVEL,
        GZIP_MIN_BYTES,
        PARQUET_MEDIA_TYPE,
        SERVE_ARCHIVE_COMPRESSION_LEVEL,
        GZipAcceptEncodingGuard,
        NotAcceptableFormatError,
        render_json_response,
        resolve_response_format,
    )
    from bibr.serve.jobs import MemoryJobStore, register_job_routes

    # 1. RFC 9110 Accept negotiation keeps JSON default, respects q-values, and rejects bad types.
    assert resolve_response_format(None, "") == "json"
    assert resolve_response_format(None, "*/*") == "json"
    assert resolve_response_format("bibr", "") == "bibr"
    assert resolve_response_format(None, ARCHIVE_MIMETYPE) == "bibr"
    assert resolve_response_format(None, f"{ARCHIVE_MIMETYPE}, application/json;q=0.9") == "bibr"
    assert resolve_response_format(None, f"application/json, {ARCHIVE_MIMETYPE};q=0.1") == "json"
    assert resolve_response_format(None, f"{ARCHIVE_MIMETYPE};q=0, application/json") == "json"
    # The header that Java's HttpURLConnection sends when nobody sets one.
    java = "text/html, image/gif, image/jpeg, *; q=.2, */*; q=.2"
    assert resolve_response_format(None, java) == "json"
    with pytest.raises(NotAcceptableFormatError):
        resolve_response_format(None, f"{ARCHIVE_MIMETYPE}2")
    with pytest.raises(NotAcceptableFormatError):
        resolve_response_format(None, "text/plain")

    payload = _export_paper_payload(_demo_paper(with_refs=True))
    # Direct render_json_response (used by POST /papers/extract?format=bibr).
    direct_resp = render_json_response(payload, "zstd, gzip", fmt="bibr")
    assert direct_resp.media_type == ARCHIVE_MIMETYPE
    assert "content-encoding" not in direct_resp.headers
    assert direct_resp.headers["content-disposition"].endswith('.bibr"')
    assert direct_resp.headers["vary"] == "Accept"
    assert is_bibr_archive(direct_resp.body)
    direct_path = tmp_path / "direct.bibr"
    direct_path.write_bytes(direct_resp.body)
    assert read_archive(direct_path) == payload
    assert inspect_archive(direct_path).compression_level == SERVE_ARCHIVE_COMPRESSION_LEVEL

    # Hostile / Windows-reserved paper_id falls back to paper.bibr in Content-Disposition.
    for weird_id in ("../escape", "..", "CON", "a.", ""):
        weird_resp = render_json_response({**payload, "paper_id": weird_id or "x"}, "", fmt="bibr")
        if weird_id:
            assert weird_resp.headers["content-disposition"] == 'attachment; filename="paper.bibr"'

    store = MemoryJobStore()
    j1 = await store.create(filename="a.pdf")
    j2 = await store.create(filename="b.pdf")
    j3 = await store.create(filename="a_dup.pdf")
    await store.set_succeeded(j1.job_id, payload)
    await store.set_succeeded(j2.job_id, {**payload, "paper_id": "paper-2"})
    await store.set_succeeded(j3.job_id, payload)  # duplicate paper_id across distinct jobs

    # Mount with production GZipMiddleware + GZipAcceptEncodingGuard!
    app = FastAPI()
    app.add_middleware(
        GZipMiddleware,
        minimum_size=GZIP_MIN_BYTES,
        compresslevel=GZIP_COMPRESSLEVEL,
        exclude_content_types=(
            *DEFAULT_EXCLUDED_CONTENT_TYPES,
            ARCHIVE_MEDIA_TYPE,
            PARQUET_MEDIA_TYPE,
        ),
    )
    app.add_middleware(GZipAcceptEncodingGuard)
    register_job_routes(app, store=store, upload_store=object(), tracker=object())
    with TestClient(app) as client:
        # 2. GET /papers/jobs/{id}/result?format=bibr is NOT double-gzipped by middleware!
        r_bibr = client.get(
            f"/papers/jobs/{j1.job_id}/result?format=bibr",
            headers={"Accept-Encoding": "gzip"},
        )
        assert r_bibr.status_code == 200
        assert r_bibr.headers["content-type"] == ARCHIVE_MIMETYPE
        assert "content-encoding" not in r_bibr.headers
        assert "accept" in r_bibr.headers.get("vary", "").lower()
        assert is_bibr_archive(r_bibr.content)
        p_single = tmp_path / "single.bibr"
        p_single.write_bytes(r_bibr.content)
        assert read_archive(p_single) == payload

        # 3. Accept negotiation with JSON fallback q-value and 406 rejection
        r_accept = client.get(
            f"/papers/jobs/{j1.job_id}/result",
            headers={"Accept": f"{ARCHIVE_MIMETYPE}, application/json;q=0.9"},
        )
        assert r_accept.status_code == 200
        assert r_accept.headers["content-type"] == ARCHIVE_MIMETYPE
        assert is_bibr_archive(r_accept.content)

        r_json_pref = client.get(
            f"/papers/jobs/{j1.job_id}/result",
            headers={"Accept": f"{ARCHIVE_MIMETYPE};q=0, application/json"},
        )
        assert r_json_pref.status_code == 200
        assert r_json_pref.headers["content-type"] == "application/json"
        assert "accept" in r_json_pref.headers.get("vary", "").lower()

        r_406 = client.get(
            f"/papers/jobs/{j1.job_id}/result",
            headers={"Accept": "text/plain"},
        )
        assert r_406.status_code == 406

        # 3b. Accept-Encoding: gzip;q=0 is respected even with GZipMiddleware mounted!
        r_nogzip = client.get(
            f"/papers/jobs/{j1.job_id}/result",
            headers={"Accept-Encoding": "gzip;q=0"},
        )
        assert r_nogzip.status_code == 200
        assert "content-encoding" not in r_nogzip.headers

        # 4. ?tables= + ?format=bibr rejected cleanly with 400
        r_bad = client.get(f"/papers/jobs/{j1.job_id}/result?format=bibr&tables=metadata")
        assert r_bad.status_code == 400

        # 5. POST /papers/jobs/results with format="bibr" (unique paper_ids, no middleware gzip)
        r_bulk = client.post(
            "/papers/jobs/results",
            json={"job_ids": [j1.job_id, j2.job_id], "format": "bibr"},
            headers={"Accept-Encoding": "gzip"},
        )
        assert r_bulk.status_code == 200
        assert r_bulk.headers["content-type"] == ARCHIVE_MIMETYPE
        assert "content-encoding" not in r_bulk.headers
        assert r_bulk.headers["x-bibr-succeeded-count"] == "2"
        assert r_bulk.headers["x-bibr-missing-count"] == "0"
        assert is_bibr_archive(r_bulk.content)
        p_bulk = tmp_path / "bulk.bibr"
        p_bulk.write_bytes(r_bulk.content)
        docs = list(iter_archive(p_bulk, verify=True))
        assert [d["paper_id"] for d in docs] == [payload["paper_id"], "paper-2"]
        info_bulk = inspect_archive(p_bulk)
        assert info_bulk.profile == "full"
        assert info_bulk.compression_level == SERVE_ARCHIVE_COMPRESSION_LEVEL

        # 5b. Duplicate paper_id across distinct jobs returns 409 Conflict instead of silent drop
        r_dup = client.post(
            "/papers/jobs/results",
            json={"job_ids": [j1.job_id, j2.job_id, j3.job_id], "format": "bibr"},
        )
        assert r_dup.status_code == 409
        assert "Duplicate paper_id" in r_dup.json()["detail"]

        # 6. POST /papers/jobs/results with format="bibr", profile="core"
        r_core = client.post(
            "/papers/jobs/results",
            json={"job_ids": [j1.job_id], "format": "bibr", "profile": "core"},
        )
        assert r_core.status_code == 200
        p_core = tmp_path / "core.bibr"
        p_core.write_bytes(r_core.content)
        assert inspect_archive(p_core).profile == "core"

        # 7. Validation errors for incompatible options on /papers/jobs/results
        assert (
            client.post(
                "/papers/jobs/results",
                json={"job_ids": [j1.job_id], "format": "bibr", "tables": ["metadata"]},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/papers/jobs/results",
                json={"job_ids": [j1.job_id], "format": "jsonl-zst", "profile": "core"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/papers/jobs/results",
                json={"job_ids": [j1.job_id], "format": "bibr", "profile": "invalid"},
            ).status_code
            == 400
        )

        # 8. Empty result set produces valid 0-paper .bibr archive
        r_empty = client.post(
            "/papers/jobs/results",
            json={"job_ids": ["nonexistent"], "format": "bibr"},
        )
        assert r_empty.status_code == 200
        assert r_empty.headers["x-bibr-succeeded-count"] == "0"
        assert r_empty.headers["x-bibr-missing-count"] == "1"
        p_empty = tmp_path / "empty.bibr"
        p_empty.write_bytes(r_empty.content)
        assert list(iter_archive(p_empty, verify=True)) == []

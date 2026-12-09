"""Readiness payload info-disclosure gating (audit L1)."""

import pytest

pytest.importorskip("fastapi")


def _ocr_transport(health=200, models_status=200, model_ids=("glm-ocr",)):
    import httpx

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(health, json={})
        if request.url.path == "/v1/models":
            return httpx.Response(models_status, json={"data": [{"id": mid} for mid in model_ids]})
        return httpx.Response(404, json={})

    return httpx.MockTransport(handler)


def _ready_client(monkeypatch, settings, transport):
    import httpx
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import bibr.serve.app as app_mod

    class _Server:
        def __init__(self):
            self.app = FastAPI()

    class _PinnedClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            super().__init__(transport=transport, timeout=5.0)

    monkeypatch.setattr(httpx, "AsyncClient", _PinnedClient)
    server = _Server()
    app_mod._register_readiness_route(server, settings)
    return TestClient(server.app)


def test_readiness_payload_hides_detail_when_not_authenticated():
    from bibr.config import Settings
    from bibr.serve.app import readiness_payload

    checks = {"ocr": "ok", "redis": "ok"}
    full = readiness_payload("ready", checks, Settings, include_detail=True)
    assert full["checks"] == checks
    assert "build_sha" in full

    minimal = readiness_payload("not_ready", checks, Settings, include_detail=False)
    assert minimal == {"status": "not_ready"}
    assert "build_sha" not in minimal
    assert "checks" not in minimal


def test_wildcard_cors_disables_credentials():
    """`*` origins + credentials would reflect any Origin — credentials off (L3)."""
    from bibr.serve.app import _safe_cors_credentials

    assert _safe_cors_credentials(["*"], True) is False
    assert _safe_cors_credentials(["https://app.example"], True) is True
    assert _safe_cors_credentials(["*"], False) is False


def test_ready_is_not_ready_when_the_alias_is_not_served(monkeypatch):
    """/health 200 while /v1/models lacks the alias: every PDF would block
    then 502, so /ready must fail with the missing alias named."""
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    client = _ready_client(
        monkeypatch, settings, _ocr_transport(models_status=200, model_ids=("paddle-ocr-vl-1.6",))
    )
    resp = client.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["checks"]["ocr"] == "model_missing (glm-ocr)"


def test_ready_reports_unauthorized_when_models_needs_a_key(monkeypatch):
    """/health answers without auth; a 401 on /v1/models means OCR_API_KEY
    is wrong and must be reported as such, not as a model problem."""
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    client = _ready_client(monkeypatch, settings, _ocr_transport(models_status=401))
    resp = client.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["checks"]["ocr"] == "unauthorized (401; check OCR_API_KEY)"


def test_ready_stays_ready_when_the_alias_is_served(monkeypatch):
    """Guard: a healthy server listing the expected alias still reads ready."""
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    client = _ready_client(monkeypatch, settings, _ocr_transport())
    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.json()["checks"]["ocr"] == "ok"


def test_ready_names_a_malformed_models_body(monkeypatch):
    """A 200 /v1/models body without a data/id list is unhealthy, and the
    detail must say the body is bad — not blame a status that was 200."""
    import httpx

    from bibr.config import GlobalSettings

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"unexpected": "shape"})

    settings = GlobalSettings()
    client = _ready_client(monkeypatch, settings, httpx.MockTransport(handler))
    resp = client.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["checks"]["ocr"] == "unhealthy (bad /v1/models body)"


def test_ready_returns_503_when_worker_is_not_ready(monkeypatch):
    """While the managed inference worker is restarting or dead, /ready must
    fail closed with 503 so load balancers stop routing traffic here."""
    from types import SimpleNamespace

    import httpx
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import bibr.serve.app as app_mod
    from bibr.config import GlobalSettings

    class _Server:
        def __init__(self, ready: bool):
            self.app = FastAPI()
            self.worker = SimpleNamespace(ready=ready)

    transport = _ocr_transport()

    class _PinnedClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            super().__init__(transport=transport, timeout=5.0)

    monkeypatch.setattr(httpx, "AsyncClient", _PinnedClient)
    server = _Server(ready=False)
    app_mod._register_readiness_route(server, GlobalSettings())
    client = TestClient(server.app)

    resp = client.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["status"] == "not_ready"
    assert resp.json()["checks"]["worker"] == "not_ready"

    server.worker.ready = True
    resp_ok = client.get("/ready")
    assert resp_ok.status_code == 200
    assert "worker" not in resp_ok.json()["checks"]


def test_ready_retries_redis_cache_after_init_failure(monkeypatch):
    """A transient failure initializing ResponseCache must report redis=error
    and recover on a later probe rather than latching cache_inited forever."""
    import bibr.cache as cache_mod
    import bibr.serve.app as app_mod
    from bibr.config import GlobalSettings

    monkeypatch.setattr(app_mod, "_READINESS_PROBE_TTL_SECONDS", 0.0)

    attempts = {"n": 0}

    class _FakeRedis:
        async def ping(self):
            return True

    class _FlakyCache:
        def __init__(self, *args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("redis dns transient failure")
            self._redis = _FakeRedis()

    monkeypatch.setattr(cache_mod, "ResponseCache", _FlakyCache)
    settings = GlobalSettings()
    settings.cache.enabled = True
    settings.redis.url = "redis://localhost:6379/0"

    client = _ready_client(monkeypatch, settings, _ocr_transport())
    first = client.get("/ready")
    assert first.status_code == 503
    assert first.json()["checks"]["redis"] == "error"

    second = client.get("/ready")
    assert second.status_code == 200
    assert second.json()["checks"]["redis"] == "ok"
    assert attempts["n"] == 2

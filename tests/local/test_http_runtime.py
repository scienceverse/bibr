from __future__ import annotations

import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bibr.local.http_runtime import LocalHttpError, request_bytes


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok": true}')

    def log_message(self, format, *args):  # noqa: A002, ARG002
        pass


def test_request_bytes_reads_local_http_response():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        status, reason, body = request_bytes(f"http://127.0.0.1:{server.server_port}/health")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert status == 200
    assert reason == "OK"
    assert body == b'{"ok": true}'


def test_request_bytes_rejects_non_http_schemes():
    with pytest.raises(LocalHttpError):
        request_bytes("file:///etc/passwd")


def test_a_slow_start_is_reported_once_a_minute(monkeypatch, caplog):
    """A first start downloads the model. Ten silent minutes looked like a hang."""
    from types import SimpleNamespace

    from bibr.local import http_runtime

    now = 1000.0
    monkeypatch.setattr(http_runtime, "time", SimpleNamespace(monotonic=lambda: now))
    log = logging.getLogger("bibr.local.llama_cpp")
    notes = http_runtime.StartupNotes(log, "llama.cpp", deadline=1600.0, timeout=600)
    lines = {}

    with caplog.at_level(logging.INFO, logger="bibr.local.llama_cpp"):
        for _ in range(65):
            now += 2
            notes.tick()
            if caplog.records:
                lines[now - 1000] = caplog.records.pop().getMessage()
                caplog.clear()

    assert lines == {
        60: "llama.cpp is still starting after 1 min (bibr waits up to 10 min). "
        "The first start also downloads the model.",
        120: "llama.cpp is still starting after 2 min (bibr waits up to 10 min). "
        "The first start also downloads the model.",
    }

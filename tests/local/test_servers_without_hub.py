"""Starting a model server while Hugging Face cannot be reached.

vLLM and SGLang ask the Hub for the files of a model at each start, also when the cache
has all of them, and give up without an answer.
"""

from __future__ import annotations

import http.server
import threading

import pytest
from huggingface_hub import constants

from bibr.local.http_runtime import vllm_server_env
from bibr.local.sglang_ocr import _sglang_server_env
from bibr.utils import hf_cache
from bibr.utils.hf_cache import hub_answers  # the real one: conftest replaces the attribute

SERVERS = [
    pytest.param(lambda: vllm_server_env("key"), id="vllm"),
    pytest.param(_sglang_server_env, id="sglang"),
]


@pytest.fixture(autouse=True)
def _online(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)


@pytest.mark.parametrize("server_env", SERVERS)
def test_a_server_uses_the_models_that_are_here_when_the_hub_is_silent(
    server_env, monkeypatch, caplog
):
    monkeypatch.setattr(hf_cache, "hub_answers", lambda: False)

    with caplog.at_level("INFO", logger="bibr"):
        assert server_env()["HF_HUB_OFFLINE"] == "1"

    assert "Hugging Face does not answer" in caplog.text


@pytest.mark.parametrize("server_env", SERVERS)
def test_a_server_may_download_when_the_hub_answers(server_env, monkeypatch):
    monkeypatch.setattr(hf_cache, "hub_answers", lambda: True)

    assert "HF_HUB_OFFLINE" not in server_env()


@pytest.mark.parametrize("server_env", SERVERS)
def test_nobody_asks_the_hub_in_offline_mode(server_env, monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(hf_cache, "hub_answers", lambda: pytest.fail("asked the Hub"))

    assert server_env()["HF_HUB_OFFLINE"] == "1"


@pytest.fixture
def hub(monkeypatch):
    """A Hub that answers with ``hub.status``."""

    class Answer(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(self.server.status)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Answer)
    server.status = 200
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(constants, "ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(("status", "answers"), [(200, True), (404, True), (503, False)])
def test_an_answer_is_anything_but_a_fault_of_the_hub(hub, status, answers):
    hub.status = status

    assert hub_answers() is answers


def test_no_connection_is_no_answer(monkeypatch):
    monkeypatch.setattr(constants, "ENDPOINT", "http://127.0.0.1:9")  # nobody listens there

    assert hub_answers() is False

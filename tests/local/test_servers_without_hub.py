"""Starting a model server while Hugging Face cannot be reached.

vLLM and SGLang ask the Hub for the files of a model at each start, also when the cache
has all of them, and give up without an answer.
"""

from __future__ import annotations

import http.server
import threading
from pathlib import Path
from unittest.mock import MagicMock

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


# llama.cpp asks the Hub at each start too, waits five seconds for an answer, and then
# opens the files it has. bibr gives it those files, so that it asks nobody.

_GGUF = "org/reader-GGUF:Q8_0"


@pytest.fixture
def gguf_cache(tmp_path, monkeypatch):
    """Put files of ``org/reader-GGUF`` into an empty Hugging Face cache."""
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--org--reader-GGUF"

    def put(*names: str) -> Path:
        snapshot = repo / "snapshots" / ("a" * 40)
        snapshot.mkdir(parents=True, exist_ok=True)
        (repo / "refs").mkdir(exist_ok=True)
        (repo / "refs" / "main").write_text("a" * 40)
        for name in names:
            (snapshot / name).write_bytes(b"GGUF")
        return snapshot

    return put


@pytest.fixture
def llama_start(monkeypatch):
    """Start llama.cpp without a process; returns its command line and its environment."""
    from bibr.local import llama_cpp

    popen = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(llama_cpp, "find_llama_server", lambda: ["llama-server"])
    monkeypatch.setattr(llama_cpp, "supported_flags", lambda _prefix: frozenset())
    monkeypatch.setattr(llama_cpp.subprocess, "Popen", popen)
    monkeypatch.setattr(llama_cpp.LlamaCppServer, "_wait_until_healthy", lambda self, _t: None)

    def start(role: str = "ocr", model: str = _GGUF) -> tuple[list[str], dict[str, str]]:
        server = llama_cpp.LlamaCppServer(model=model, port=8770, role=role)
        server._process = None
        server.shutdown()
        return popen.call_args.args[0], popen.call_args.kwargs["env"]

    return start


def test_llama_cpp_opens_the_model_that_is_here(gguf_cache, llama_start):
    snapshot = gguf_cache("reader-Q8_0.gguf", "mmproj-reader-Q8_0.gguf")

    command, _env = llama_start()

    assert "-hf" not in command
    assert command[command.index("-m") + 1] == str(snapshot / "reader-Q8_0.gguf")
    assert command[command.index("--mmproj") + 1] == str(snapshot / "mmproj-reader-Q8_0.gguf")
    # The server still answers under the name that bibr asks for.
    assert command[command.index("--alias") + 1] == _GGUF


def test_llama_cpp_reads_text_without_a_projector(gguf_cache, llama_start):
    snapshot = gguf_cache("reader-Q8_0.gguf")

    command, _env = llama_start(role="llm")

    assert command[command.index("-m") + 1] == str(snapshot / "reader-Q8_0.gguf")
    assert "--mmproj" not in command


@pytest.mark.parametrize(
    "names",
    [
        pytest.param((), id="nothing"),
        pytest.param(("reader-Q8_0.gguf",), id="no-projector"),
        pytest.param(("mmproj-reader-Q8_0.gguf",), id="no-model"),
        pytest.param(("reader-Q4_K_M.gguf", "mmproj-reader-Q8_0.gguf"), id="another-size"),
        pytest.param(
            ("reader-Q8_0-00001-of-00002.gguf", "mmproj-reader-Q8_0.gguf"), id="half-of-it"
        ),
        pytest.param(
            ("reader-Q8_0.gguf", "mmproj-reader-Q8_0.gguf", "mmproj-reader-f16.gguf"),
            id="two-projectors",
        ),
    ],
)
def test_llama_cpp_fetches_what_is_missing_or_unclear(names, gguf_cache, llama_start):
    if names:
        gguf_cache(*names)

    command, env = llama_start()

    assert command[command.index("-hf") + 1] == _GGUF
    assert "-m" not in command
    assert "LLAMA_ARG_OFFLINE" not in env


def test_a_download_that_was_cut_off_does_not_count(gguf_cache, llama_start):
    """The cache links to a file that is not there."""
    snapshot = gguf_cache("mmproj-reader-Q8_0.gguf")
    try:
        (snapshot / "reader-Q8_0.gguf").symlink_to(snapshot / "gone")
    except OSError:
        pytest.skip("no symbolic links here")

    assert "-hf" in llama_start()[0]


def test_llama_cpp_never_asks_the_hub_in_offline_mode(monkeypatch, gguf_cache, llama_start):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)

    _command, env = llama_start()

    assert env["LLAMA_ARG_OFFLINE"] == "1"


def test_rapid_mlx_and_vllm_mlx_set_offline_env_when_hub_is_silent(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import ocr as ocr_mod
    from bibr.local import rapid_mlx as rapid_mod

    monkeypatch.setattr(hf_cache, "hub_answers", lambda: False)

    # RapidMlxServer._subprocess_env
    srv = rapid_mod.RapidMlxServer.__new__(rapid_mod.RapidMlxServer)
    srv._settings = GlobalSettings()
    env = srv._subprocess_env()
    assert env["HF_HUB_OFFLINE"] == "1"

    # VllmMlxServer passes env with HF_HUB_OFFLINE=1 to Popen
    captured: dict[str, object] = {}

    def fake_popen(_cmd, **kwargs):
        captured["env"] = kwargs["env"]
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr(ocr_mod, "guard_managed_server_port", lambda *_a, **_k: False)
    monkeypatch.setattr("bibr.local.vllm_mlx_runtime.vllm_mlx_unavailable_reason", lambda: None)
    monkeypatch.setattr("bibr.local.hub_pins.fetch_pinned_build", lambda *_a, **_k: None)
    monkeypatch.setattr(ocr_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(ocr_mod.VllmMlxServer, "_wait_until_ready", lambda self: None)

    vllm_mlx = ocr_mod.VllmMlxServer(model="mlx-community/Qwen3.5-4B-MLX-4bit", port=8774)
    vllm_mlx._process = None
    vllm_mlx.shutdown()
    assert captured["env"]["HF_HUB_OFFLINE"] == "1"

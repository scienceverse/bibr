"""The install hints name a command that works for the bibr that is running."""

from __future__ import annotations

import sys

import pytest

_PYTHON = f"{sys.version_info.major}.{sys.version_info.minor}"


@pytest.fixture
def uv_tool(tmp_path, monkeypatch):
    """bibr installed with ``uv tool install 'bibr[mcp]'``."""
    (tmp_path / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "bibr", extras = ["mcp"] }]\n'
    )
    monkeypatch.setattr(sys, "prefix", str(tmp_path))


def test_a_uv_tool_keeps_its_extras_and_adds_the_new_one(uv_tool):
    from bibr.utils.extras import install_hint

    assert install_hint("torch") == f'uv tool install --python {_PYTHON} "bibr[mcp,torch]"'


def test_other_installations_get_their_own_commands(tmp_path, monkeypatch):
    from bibr.utils.extras import install_hint

    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    hint = install_hint("torch")

    assert 'pip install "bibr[torch]"' in hint
    assert 'uv add "bibr[torch]"' in hint
    assert "uv sync --extra torch" in hint


def test_no_hint_sends_a_uv_tool_to_uv_sync(uv_tool, monkeypatch):
    """`uv sync` needs a source checkout: in any other folder it finds no project."""
    import importlib.util

    from bibr.config import Settings
    from bibr.exceptions import UpstreamServiceError
    from bibr.local.cli import doctor, run_config
    from bibr.local.ocr import VllmMlxServer
    from bibr.ocr import registry
    from bibr.utils import ml_extra

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name in {"torch", "vllm"} else find_spec(name, *a),
    )
    monkeypatch.setattr("shutil.which", lambda name, *a, **k: None)
    monkeypatch.setattr(registry, "paddle_vllm_unavailable_reason", lambda **k: None)
    monkeypatch.setattr("bibr.local.llm_models.detect_hardware", lambda: ("mlx", 32.0))
    monkeypatch.setattr("bibr.local.vllm_mlx_runtime.vllm_mlx_unavailable_reason", lambda: "gone")
    monkeypatch.setattr(Settings.ml, "runtime", "torch")
    monkeypatch.setattr(Settings, "REF_SEG_STRATEGY", None)
    monkeypatch.setattr(Settings, "REF_PARSE_STRATEGY", "ner")
    hints = [
        ml_extra.torch_extra_hint(),
        registry.local_runtime_unavailable_reason("paddle-vllm"),
        run_config._local_llm_backend_blocker("vllm-mlx"),
    ]
    with pytest.raises(UpstreamServiceError) as refused:
        VllmMlxServer(model="some/model", port=1)
    hints.append(str(refused.value))
    doctor._check_ref_strategies(lambda msg: None, lambda msg, hint="": hints.append(hint))

    assert len(hints) == 5
    for hint in hints:
        assert "uv tool install --python" in hint
        assert "uv sync" not in hint

"""bibr reports nothing about its use, and neither do the libraries it runs."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

_OPEN_A_MODEL = """
import bibr  # noqa: F401
import numpy as np
import onnxruntime as ort
from bibr.utils import onnx_graph_opt as g

graph = g._OnnxGraph(
    name="g",
    nodes=[g._OnnxNode("MatMul", ["a", "w"], ["y"], name="product")],
    initializers=[g._OnnxInit.from_array("w", np.ones((8, 8), np.float32))],
    inputs=[g._make_tensor_value_info("a", g._DT_FLOAT, ["batch", 8])],
    outputs=[g._make_tensor_value_info("y", g._DT_FLOAT, ["batch", 8])],
)
model = g._OnnxModel(opsets=[("", 17)], graph=graph).encode()
session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
session.run(None, {"a": np.ones((1, 8), np.float32)})
"""


def _python(code: str, home, **settings: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in {"ORT_DISABLE_TELEMETRY"}}
    for name in ("HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "XDG_CACHE_HOME"):
        env[name] = str(home)
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=env | settings,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_onnx_runtime_sends_no_reports_to_microsoft(tmp_path):
    """Its official builds do by default, and first store an identifier of the computer."""
    pytest.importorskip("onnxruntime")

    _python(_OPEN_A_MODEL, tmp_path)

    assert [str(f.relative_to(tmp_path)) for f in tmp_path.rglob("*onnxruntime*")] == []


@pytest.fixture
def order(monkeypatch):
    """What comes first: the usage events go off, or a model opens."""
    ort = pytest.importorskip("onnxruntime")
    seen: list[str] = []
    session = ort.InferenceSession

    def opened(*args, **kwargs):
        seen.append("model")
        return session(*args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", opened)
    monkeypatch.setattr(ort, "disable_telemetry_events", lambda: seen.append("off"))
    return seen


def test_windows_gets_no_usage_events(order, monkeypatch, tmp_path):
    """ONNX Runtime's Windows build hands them to Windows, whatever the variable says."""
    pytest.importorskip("onnx")
    from bibr.statement_tagger.pipeline import _load
    from tests.statement_tagger.bundle import write_bundle

    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "1")

    _load(str(write_bundle(tmp_path / "tagger")), None, device="cpu")

    assert order[0] == "off"
    assert "model" in order


@pytest.mark.parametrize(("value", "switched"), [("1", ["off"]), ("true", ["off"]), ("0", [])])
def test_the_usage_events_follow_the_variable(order, monkeypatch, value, switched):
    from bibr.utils.onnx_providers import import_onnxruntime

    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", value)

    import_onnxruntime()

    assert order == switched


def test_a_choice_of_your_own_about_these_reports_stays(tmp_path):
    show = "import os, bibr; print(os.environ['ORT_DISABLE_TELEMETRY'])"

    assert _python(show, tmp_path) == "1"
    assert _python(show, tmp_path, ORT_DISABLE_TELEMETRY="0") == "0"

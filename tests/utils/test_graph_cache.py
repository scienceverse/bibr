"""The cache of ONNX Runtime's optimized CPU graphs: a graph file and a weights file per model."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import numpy as np
import pytest

from bibr.utils import onnx_providers
from bibr.utils.onnx_graph_opt import (
    _DT_FLOAT,
    _make_tensor_value_info,
    _OnnxGraph,
    _OnnxInit,
    _OnnxModel,
    _OnnxNode,
)

ort = pytest.importorskip("onnxruntime")

_N = 128
_WEIGHTS = np.arange(_N * _N, dtype=np.float32).reshape(_N, _N)
_INPUT = np.ones((1, _N), np.float32)


@pytest.fixture
def cache(monkeypatch, tmp_path) -> Path:
    monkeypatch.delenv("BIBR_ORT_GRAPH_CACHE", raising=False)
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


@pytest.fixture
def source(tmp_path) -> Path:
    """A model ``y = a @ w`` whose weights are large enough for a file of their own."""
    graph = _OnnxGraph(
        name="g",
        nodes=[_OnnxNode("MatMul", ["a", "w"], ["y"], name="product")],
        initializers=[_OnnxInit.from_array("w", _WEIGHTS)],
        inputs=[_make_tensor_value_info("a", _DT_FLOAT, ["batch", _N])],
        outputs=[_make_tensor_value_info("y", _DT_FLOAT, ["batch", _N])],
    )
    path = tmp_path / "model.onnx"
    path.write_bytes(_OnnxModel(opsets=[("", 17)], graph=graph).encode())
    return path


@pytest.fixture
def opened(monkeypatch) -> list[Path]:
    """The files ONNX Runtime opened, in order."""
    onnx_providers.cpu_clips_int8_sums(ort)  # opens a model of its own, once per process
    paths = []
    open_session = ort.InferenceSession

    def record(path, *args, **kwargs):
        paths.append(Path(path))
        return open_session(path, *args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", record)
    return paths


def _open(source: Path):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return onnx_providers.open_ort_session(ort, source, options, ["CPUExecutionProvider"])


def _is_right(session) -> bool:
    return np.array_equal(session.run(None, {"a": _INPUT})[0], _INPUT @ _WEIGHTS)


def _files(cache: Path) -> tuple[Path, Path]:
    """The graph and its weights, which must be all there is."""
    graph, weights = sorted(cache.iterdir())
    assert (graph.suffix, weights.name) == (".onnx", f"{graph.stem}.weights")
    return graph, weights


def test_the_weights_get_a_file_of_their_own(cache, source, opened):
    assert _is_right(_open(source))

    graph, weights = _files(cache)
    assert weights.stat().st_size == _WEIGHTS.nbytes > 10 * graph.stat().st_size
    # The first session runs on the cached files too, and later ones only open them.
    assert opened == [source, graph]
    assert _is_right(_open(source))
    assert opened == [source, graph, graph]
    assert _files(cache) == (graph, weights)


def test_no_files_with_the_cache_switched_off(cache, source, monkeypatch):
    monkeypatch.setenv("BIBR_ORT_GRAPH_CACHE", "off")

    assert _is_right(_open(source))
    assert not cache.exists()


def _empty(file: Path) -> None:
    file.write_bytes(b"")


def _cut(file: Path) -> None:
    file.write_bytes(file.read_bytes()[:-1])


# A missing graph is also what a crash between the two files leaves.
@pytest.mark.parametrize("damage", [Path.unlink, _empty, _cut])
@pytest.mark.parametrize("which", [0, 1], ids=["graph", "weights"])
def test_a_missing_or_cut_file_is_written_again(cache, source, opened, which, damage):
    _open(source)
    damage(_files(cache)[which])

    assert _is_right(_open(source))

    (graph,) = cache.glob("*.onnx")
    opened.clear()
    assert _is_right(_open(source))
    assert opened == [graph]


@pytest.mark.parametrize(("moment", "pairs"), [("fsync", 1), ("replace", 2)])
def test_two_processes_write_at_once(cache, source, monkeypatch, moment, pairs):
    """The other one fills the cache before this one's files get there, or between the two."""
    real, others = getattr(os, moment), []

    def interrupted(*args):
        real(*args)
        if not others:
            monkeypatch.setattr(os, moment, real)
            others.append((_open(source), set(cache.glob("*.weights"))))

    monkeypatch.setattr(os, moment, interrupted)
    session = _open(source)

    ((other, weights_then),) = others
    assert _is_right(session)
    assert _is_right(other)
    assert _is_right(_open(source))
    # Nobody deletes weights that the other one may have mapped.
    assert weights_then <= set(cache.glob("*.weights"))
    assert len(list(cache.glob("*.onnx"))) == pairs


def _full_disk(fd) -> None:
    raise OSError(errno.ENOSPC, "No space left on device")


def _refuse_the_graph(src, dst, *, replace=os.replace) -> None:
    if Path(dst).suffix == ".onnx":
        raise PermissionError(errno.EACCES, "used by another process")
    replace(src, dst)


@pytest.mark.parametrize(
    ("call", "failure"), [("fsync", _full_disk), ("replace", _refuse_the_graph)]
)
def test_a_failed_write_leaves_nothing_behind(cache, source, monkeypatch, caplog, call, failure):
    monkeypatch.setattr(os, call, failure)

    assert _is_right(_open(source))
    assert "opening it uncached" in caplog.text
    assert not list(cache.iterdir())


def test_a_graph_that_never_loads_leaves_nothing_behind(cache, source, monkeypatch):
    open_session = ort.InferenceSession

    def refuse_the_cache(path, *args, **kwargs):
        if Path(path).parent == cache:
            raise RuntimeError("this file system cannot map files")
        return open_session(path, *args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", refuse_the_cache)

    assert _is_right(_open(source))
    assert not list(cache.iterdir())


def test_a_cache_folder_that_cannot_be_made(source, monkeypatch, caplog):
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(source / "cache"))

    assert _is_right(_open(source))
    assert not caplog.text

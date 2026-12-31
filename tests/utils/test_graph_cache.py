"""The cache of ONNX Runtime's optimized CPU graphs: a graph file and a weights file per model."""

from __future__ import annotations

import errno
import hashlib
import os
import platform
import time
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
    get_optimized_model_path,
)

ort = pytest.importorskip("onnxruntime")

_N = 128
_WEIGHTS = np.arange(_N * _N, dtype=np.float32).reshape(_N, _N)
_INPUT = np.ones((1, _N), np.float32)


@pytest.fixture
def cache(monkeypatch, tmp_path) -> Path:
    monkeypatch.delenv("BIBR_ORT_GRAPH_CACHE", raising=False)
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(onnx_providers, "_save_failure_said", False, raising=False)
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
    # With prepacked constant initializers (ORT >= 1.20), the weights file holds
    # both raw initializers and zero-copy mmap'd MLAS prepacked buffers.
    assert weights.stat().st_size >= _WEIGHTS.nbytes > 10 * graph.stat().st_size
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


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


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
    assert "It still works" in caplog.text
    assert not list(cache.iterdir())


def test_a_full_disk_is_said_once_and_in_one_line(cache, source, monkeypatch, caplog):
    """Every model hits the same full disk."""
    monkeypatch.setattr(os, "fsync", _full_disk)
    second = source.with_name("second.onnx")
    second.write_bytes(source.read_bytes())

    with caplog.at_level("WARNING", logger="bibr"):
        assert _is_right(_open(source))
        assert _is_right(_open(second))

    assert _warnings(caplog) == [
        f"bibr could not save its optimized copies of the models in {cache} (about 3 GB): "
        "No space left on device. It still works, but opening the models takes longer each time."
    ]


def test_the_system_says_why_onnx_runtime_could_not_write(cache, source, monkeypatch, caplog):
    """ONNX Runtime writes the weights itself, and its error names a C++ function, not the disk."""
    open_session = ort.InferenceSession

    def no_room(path, sess_options=None, **options):
        if sess_options is not None and sess_options.optimized_model_filepath:
            raise RuntimeError("[ONNXRuntimeError] : 1 : FAIL : graph.cc:5468 Failed to write")
        return open_session(path, sess_options=sess_options, **options)

    def over_quota(**_):
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    monkeypatch.setattr(ort, "InferenceSession", no_room)
    monkeypatch.setattr(onnx_providers.tempfile, "TemporaryFile", over_quota)

    with caplog.at_level("WARNING", logger="bibr"):
        assert _is_right(_open(source))

    (said,) = _warnings(caplog)
    assert "(about 3 GB): Disk quota exceeded. It still works" in said


def test_an_error_that_is_not_about_the_disk_is_cut_to_one_line(cache, source, monkeypatch, caplog):
    open_session = ort.InferenceSession

    def broken(path, sess_options=None, **options):
        if sess_options is not None and sess_options.optimized_model_filepath:
            raise RuntimeError("unknown operator\n" + "at graph.cc " * 60)
        return open_session(path, sess_options=sess_options, **options)

    monkeypatch.setattr(ort, "InferenceSession", broken)

    with caplog.at_level("WARNING", logger="bibr"):
        assert _is_right(_open(source))

    (said,) = _warnings(caplog)
    assert "(about 3 GB): unknown operator at graph.cc" in said
    assert "\n" not in said
    assert len(said) < 400 + len(str(cache))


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


def test_a_cache_folder_this_user_may_not_enter(cache, source, monkeypatch, caplog):
    """/root/.cache in a container that runs as another user. Python 3.11 and 3.12 raise in glob."""

    def refuse(*args, **kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(Path, "glob", refuse)
    monkeypatch.setattr(Path, "mkdir", refuse)

    assert _is_right(_open(source))
    assert not caplog.text


_OTHER = "0123456789abcdef01234567"


def _put(path: Path, *, read: int, written: int) -> Path:
    """A file last read and written so many days ago."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    os.utime(path, (time.time() - read * 86_400, time.time() - written * 86_400))
    return path


def test_graphs_unused_for_30_days_go_when_one_is_written(cache, source):
    names = [
        f"{_OTHER}.0123456789ab.onnx",
        f"{_OTHER}.0123456789ab.weights",
        f"{_OTHER}.onnx",
        f"{_OTHER}_opt.onnx",
        f".{_OTHER}.77.0123456789abcdef.tmp.onnx",
    ]
    unused = [_put(cache / name, read=31, written=31) for name in names]
    crashed = _put(cache / f".{_OTHER}.0123456789ab.tmp" / f"{_OTHER}.onnx", read=31, written=31)
    os.utime(crashed.parent, (0, 0))
    # bibr 0.9.5 leaves no other trace of a graph it opened than the time of reading.
    used = _put(cache / "fedcba987654321001234567.onnx", read=29, written=60)
    foreign = [
        _put(cache / name, read=99, written=99)
        for name in (
            f"gbm_te5_{_OTHER}.onnx",
            f"{_OTHER}_noop",
            "model.onnx",
            "notes.txt",
            "507f1f77bcf86cd799439011.pdf",  # a database id looks like bibr's names
            "507f191e810c19729de860ea.d/paper.json",
        )
    ]
    os.utime(foreign[-1].parent, (0, 0))

    _open(source)

    assert not [file for file in [*unused, crashed.parent] if file.exists()]
    assert all(file.exists() for file in [used, *foreign])


def test_opening_a_graph_renews_it_and_removes_nothing(cache, source, monkeypatch):
    _open(source)
    pair = _files(cache)
    unused = _put(cache / f"{_OTHER}.onnx", read=31, written=31)
    for file in pair:
        os.utime(file, (0, 0))

    _open(source)

    assert all(time.time() - file.stat().st_mtime < 3_600 for file in pair)
    assert unused.exists()

    # The graphs bibr rewrites itself lie in the same folder.
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")
    name = "NER reference parser (ONNX)"
    rewritten = get_optimized_model_path(source, target_device="cpu", model_name=name)
    os.utime(rewritten, (0, 0))
    assert get_optimized_model_path(source, target_device="cpu", model_name=name) == rewritten
    assert time.time() - rewritten.stat().st_mtime < 3_600


def test_the_file_of_bibr_0_9_5_goes_when_the_new_ones_are_there(cache, source, monkeypatch):
    size = source.stat().st_size
    fingerprint = onnx_providers._model_content_fingerprint(source, source, size)
    key = f"v2|{fingerprint}|{size}|{ort.__version__}|cpu|{platform.machine()}"
    old = _put(cache / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.onnx", read=0, written=0)
    other_model = _put(cache / f"{_OTHER}.onnx", read=0, written=0)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", _full_disk)
        _open(source)
    assert old.exists()  # bibr could not write its own files

    _open(source)
    assert not old.exists()
    assert other_model.exists()


def test_prepack_cache_toggle_and_single_pass_cpu_opt(cache, source, monkeypatch):
    """BIBR_ORT_PREPACK_CACHE=0 keeps raw-only weights; single-pass CPU opt avoids *_opt.onnx."""
    monkeypatch.setenv("BIBR_ORT_PREPACK_CACHE", "0")
    assert _is_right(_open(source))
    _graph, weights = _files(cache)
    assert weights.stat().st_size == _WEIGHTS.nbytes

    # Single-pass CPU optimization through create_session writes .onnx + .weights without *_opt.onnx.
    monkeypatch.setenv("BIBR_ORT_PREPACK_CACHE", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")
    sess, dev = onnx_providers.create_session(
        source,
        device="cpu",
        model_name="NER reference parser (ONNX)",
        allow_mlx=False,
        allow_openvino=False,
    )
    assert dev == "cpu"
    assert sess.run(None, {"a": _INPUT})[0].shape == (1, _N)
    assert not list(cache.glob("*_opt.onnx"))

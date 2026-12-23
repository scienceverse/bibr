"""Model identity on cache hits, failed switches and interleaved requests."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bibr.config import snapshot_settings
from bibr.exceptions import ModelOverrideError
from bibr.extract import ref_models
from bibr.utils import onnx_providers
from bibr.utils.model_overrides import reset_loaded_model_overrides

pytestmark = pytest.mark.usefixtures("fresh_ref_models")


@pytest.fixture(autouse=True)
def _fresh_records():
    reset_loaded_model_overrides()
    yield
    reset_loaded_model_overrides()


def test_missing_default_does_not_return_or_evict_an_override(monkeypatch):
    candidate = snapshot_settings()
    candidate.REF_GEOM_SEG_MODEL_ID = "org/candidate"
    model = SimpleNamespace(path="candidate.json")
    load = Mock(side_effect=[model, FileNotFoundError("missing default")])
    record = Mock()
    monkeypatch.setattr("bibr.extract.geom_segmenter.GeomSegmenter", load)
    monkeypatch.setattr(ref_models, "record_model_load", record)

    assert ref_models._get_geom_segmenter(candidate) is model
    assert ref_models._get_geom_segmenter() is None
    assert ref_models._get_geom_segmenter() is None
    assert ref_models._get_geom_segmenter(candidate) is model
    assert load.call_count == 2
    assert record.call_count == 2
    assert all(call.args[0] is candidate for call in record.call_args_list)


def test_transient_default_failure_retries_and_override_failure_is_strict(monkeypatch):
    candidate = snapshot_settings()
    candidate.REF_GEOM_SEG_REVISION = "candidate"
    model = object()
    load = Mock(side_effect=[TimeoutError(), model, FileNotFoundError("missing candidate")])
    monkeypatch.setattr("bibr.extract.geom_segmenter.GeomSegmenter", load)
    assert ref_models._get_geom_segmenter() is None
    assert ref_models._get_geom_segmenter() is model
    with pytest.raises(ModelOverrideError, match="missing candidate"):
        ref_models._get_geom_segmenter(candidate)
    assert ref_models._get_geom_segmenter() is model
    assert load.call_count == 3


def test_switch_during_recording_returns_each_callers_model(monkeypatch):
    """The second load finishes while the first caller is recording provenance."""
    recording = threading.Event()
    release = threading.Event()
    first, second = snapshot_settings(), snapshot_settings()
    first.REF_GEOM_SEG_REVISION = "a"
    second.REF_GEOM_SEG_REVISION = "b"

    def record(settings, env, paths):
        assert paths == [settings.REF_GEOM_SEG_REVISION]
        if settings is first:
            recording.set()
            assert release.wait(5)

    monkeypatch.setattr(
        "bibr.extract.geom_segmenter.GeomSegmenter",
        lambda path, revision: SimpleNamespace(path=revision),
    )
    monkeypatch.setattr(ref_models, "record_model_load", record)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(ref_models._get_geom_segmenter, first)
        try:
            assert recording.wait(5)
            b = pool.submit(ref_models._get_geom_segmenter, second)
            assert b.result(timeout=5).path == "b"
        finally:
            release.set()
        assert a.result(timeout=5).path == "a"


@pytest.fixture
def parser_settings(monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("BIBR_ONNX_BACKEND", "ort")
    monkeypatch.setenv("ML_ONNX_THREADS", "5")
    settings = snapshot_settings()
    settings.NER_PARSER_CKPT = str(Path(__file__).parents[1] / "fixtures" / "onnx" / "ner")
    settings.NER_DEVICE = "cpu"
    settings.ml.runtime = "onnx"
    settings.ml.onnx_threads = 2
    settings.ml.onnx_spinning = False
    settings.ml.onnx_cpu_arena = True
    settings.ml.onnx_cpu_arena_shrink = True
    return settings


def test_explicit_torch_unavailable_is_identical_warm_and_cold(parser_settings, monkeypatch):
    monkeypatch.setattr("bibr.utils.ml_runtime.torch_available", lambda: False)
    parser = ref_models._get_ner_parser(parser_settings)
    parser_settings.ml.runtime = "torch"
    with pytest.raises(ModelOverrideError, match="ML_RUNTIME=torch") as warm:
        ref_models._get_ner_parser(parser_settings)
    parser_settings.ml.runtime = "onnx"
    assert ref_models._get_ner_parser(parser_settings) is parser
    ref_models.unload_ner_parser()
    parser_settings.ml.runtime = "torch"
    with pytest.raises(ModelOverrideError, match="ML_RUNTIME=torch") as cold:
        ref_models._get_ner_parser(parser_settings)
    assert str(warm.value) == str(cold.value)


def test_onnx_cache_matches_the_session_and_cpu_fallback(parser_settings):
    get = ref_models._get_ner_parser
    ml = parser_settings.ml
    initial = get(parser_settings)
    opts = initial.session.get_session_options()
    assert opts.intra_op_num_threads == 2
    assert opts.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert isinstance(initial.session, onnx_providers._ArenaShrinkingSession)
    assert get(parser_settings) is initial

    ml.onnx_threads = 1
    updated = get(parser_settings)
    assert updated.session.get_session_options().intra_op_num_threads == 1
    assert get(parser_settings) is updated
    # The lazy GPU-OOM fallback keeps the original options even if the caller
    # mutates its settings before that session first opens.
    fallback = initial._session_on_cpu().get_session_options()
    assert fallback.intra_op_num_threads == 2
    assert not fallback.enable_cpu_mem_arena

    ml.onnx_spinning = True
    spinning = get(parser_settings)
    assert spinning is not updated
    with pytest.raises(RuntimeError, match="session.intra_op.allow_spinning"):
        spinning.session.get_session_options().get_session_config_entry(
            "session.intra_op.allow_spinning"
        )
    ml.onnx_cpu_arena_shrink = False
    unshrunk = get(parser_settings)
    assert not isinstance(unshrunk.session, onnx_providers._ArenaShrinkingSession)
    assert unshrunk.session.get_session_options().enable_cpu_mem_arena
    ml.onnx_cpu_arena = False
    no_arena = get(parser_settings)
    assert not no_arena.session.get_session_options().enable_cpu_mem_arena
    ref_models.unload_ner_parser()
    cold_opts = get(parser_settings).session.get_session_options()
    assert not cold_opts.enable_cpu_mem_arena
    assert cold_opts.intra_op_num_threads == 1


def test_parser_rechecks_changed_checkpoint_and_encoder_overrides(monkeypatch):
    settings = snapshot_settings()
    load = Mock(side_effect=lambda *a, **k: object())
    monkeypatch.setattr("bibr.ner.runtime.load_ref_parser", load)
    monkeypatch.setattr(ref_models, "record_model_load", Mock())
    get = ref_models._get_ner_parser
    for name in (
        "NER_PARSER_CKPT",
        "NER_PARSER_REVISION",
        "NER_DEVICE",
        "NER_PARSER_ENCODER",
        "NER_PARSER_ENCODER_REVISION",
    ):
        before = get(settings)
        setattr(settings, name, "cpu" if name == "NER_DEVICE" else "new")
        after = get(settings)
        assert before is not after
        assert get(settings) is after
    assert load.call_count == 6

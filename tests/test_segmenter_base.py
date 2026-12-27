"""Unit tests for shared sentence-segmenter model resolution and inference."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from bibr.config import Settings
from bibr.segmenter_base import (
    BaseSentenceSegmenter,
    _is_trivial_single_sentence,
    resolve_wtpsplit_model,
)


class _EchoSplitModel:
    def __init__(self) -> None:
        self.seen: list[str] | None = None
        self.kwargs: dict[str, object] | None = None

    def split(self, batch: list[str], **kwargs) -> list[list[str]]:
        self.seen = list(batch)
        self.kwargs = kwargs
        return [[item] for item in batch]


class _FailsOnBadModel:
    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    def split(self, batch: list[str], **kwargs) -> list[list[str]]:
        self.seen.append(list(batch))
        if any("bad" in item for item in batch):
            raise TypeError(
                "TextEncodeInput must be Union[TextInputSequence, "
                "Tuple[InputSequence, InputSequence]]"
            )
        return [[f"model:{item}"] for item in batch]


class _FakeOrtSession:
    def __init__(self, providers: list[str]) -> None:
        self._providers = providers
        self.runs: list[tuple] = []

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_provider_options(self) -> dict[str, dict[str, str]]:
        return {"CUDAExecutionProvider": {"device_id": "0"}} if "CUDA" in self._providers[0] else {}

    def run(self, output_names, input_feed, run_options=None):
        self.runs.append((output_names, input_feed, run_options))
        return [None]


class _RecordingSplitModel:
    def __init__(self, session_providers: list[str] | None = None) -> None:
        self.calls: list[tuple[list[str], dict[str, object]]] = []
        # wtpsplit-lite's SaT keeps the ORT session it opened at ``.model.ort_session``.
        self.opened_session = _FakeOrtSession(session_providers or ["CPUExecutionProvider"])
        self.model = SimpleNamespace(ort_session=self.opened_session)

    def split(self, batch: list[str], **kwargs) -> list[list[str]]:
        self.calls.append((list(batch), kwargs))
        return [[item] for item in batch]


def _build_segmenter(
    monkeypatch,
    *,
    model_name: str,
    threshold: float | None = None,
    requested_providers: list | None = None,
    session_providers: list[str] | None = None,
):
    # Constructing a segmenter probes the torch device, which lives in the
    # optional ``ml`` extra. The pure-resolution tests above need none of it.
    # exc_type: the module re-raises a plain ImportError (not the
    # ModuleNotFoundError importorskip defaults to) when torch is absent.
    pytest.importorskip(
        "bibr.utils.device",
        reason="segmenter startup needs the 'ml' extra",
        exc_type=ImportError,
    )

    model = _RecordingSplitModel(session_providers)
    init: dict[str, object] = {}

    def fake_sat(name, **kwargs):
        init["name"] = name
        init["kwargs"] = kwargs
        return model

    monkeypatch.setattr("wtpsplit_lite.SaT", fake_sat)
    # Hub models and the base tokenizer are materialised through the HF cache;
    # never touch it here.
    monkeypatch.setattr(
        "bibr.segmenter_base.materialize_hub_snapshot",
        lambda repo_id, revision: (f"/pinned/{repo_id}@{revision}", None),
    )
    monkeypatch.setattr("bibr.segmenter_base.base_tokenizer_dir", lambda: "/base-tokenizer")
    monkeypatch.setattr(
        "bibr.utils.onnx_providers.get_ort_providers",
        lambda **kwargs: requested_providers or ["CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "bibr.utils.device.report_device",
        lambda component, device, **kwargs: init.__setitem__("reported_device", device),
    )
    segmenter = BaseSentenceSegmenter(
        model_name=model_name,
        use_gpu=False,
        threshold=threshold,
    )
    return segmenter, model, init


def _write_sealed_bundle(path: Path, *, threshold: float = 0.25) -> None:
    files = {
        "model.onnx": b"raw-model",
        "model_optimized.onnx": b"optimized-model",
        "config.json": b'{"model_type":"subword-xlmr"}',
        "tokenizer/config.json": b'{"model_type":"xlm-roberta"}',
        "tokenizer/tokenizer.json": b'{"version":"1.0","model":{}}',
        "tokenizer/tokenizer_config.json": b'{"model_max_length":512}',
        "tokenizer/sentencepiece.bpe.model": b"sentencepiece-fixture",
        "MODEL_CARD.md": b"# Scientific sentence segmenter\n",
        "segmenter_staging.json": b'{"status":"unsealed"}',
        "evaluation/metrics.json": b"{}",
        "evaluation/calibration.json": b"{}",
        "evaluation/report.md": b"# Evaluation\n",
        "evaluation/gate.json": b"{}",
        "evaluation/performance.json": b"{}",
        "provenance/release_evidence.json": b"{}",
        "provenance/source_manifest.yaml": b"sources: []\n",
        "provenance/build_manifest.json": b"{}",
        "provenance/training_run.json": b"{}",
        "provenance/uv.lock": b"version = 1\n",
        "provenance/pyproject.toml": b"[project]\nname = 'segmenter-build'\n",
        "provenance/compat_probe.py": b"print('compatible')\n",
        "parity/report.json": b"{}",
    }
    for relative, content in files.items():
        destination = path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    checksums = {
        relative: hashlib.sha256((path / relative).read_bytes()).hexdigest() for relative in files
    }
    manifest = {
        "schema_version": 1,
        "threshold": threshold,
        "model_revision": checksums["model_optimized.onnx"],
        "tokenizer_model": "FacebookAI/xlm-roberta-base",
        "tokenizer_revision": "0123456789abcdef0123456789abcdef01234567",
        "tokenizer_checksums": {
            relative: checksums[relative]
            for relative in (
                "tokenizer/config.json",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "tokenizer/sentencepiece.bpe.model",
            )
        },
        "language_scope": "en",
        "windowing": {"block_size": 256, "eval_stride": 128},
        "metrics_path": "evaluation/metrics.json",
        "calibration_path": "evaluation/calibration.json",
        "evaluation_report_path": "evaluation/report.md",
        "gate_path": "evaluation/gate.json",
        "performance_path": "evaluation/performance.json",
        "release_evidence_path": "provenance/release_evidence.json",
        "source_manifest_path": "provenance/source_manifest.yaml",
        "build_manifest_path": "provenance/build_manifest.json",
        "training_run_path": "provenance/training_run.json",
        "environment_lock_path": "provenance/uv.lock",
        "environment_project_path": "provenance/pyproject.toml",
        "compat_probe_path": "provenance/compat_probe.py",
        "parity_report_path": "parity/report.json",
        "model_card_path": "MODEL_CARD.md",
        "staging_manifest_path": "segmenter_staging.json",
        "checksums": checksums,
    }
    (path / "segmenter_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    ("value", "hub_prefix"),
    [("sat-6l-sm", "segment-any-text"), ("scienceverse/bibr-sat-science-en", None)],
)
def test_resolver_distinguishes_short_and_full_hf_ids(value, hub_prefix):
    resolved = resolve_wtpsplit_model(value)

    assert resolved.model_name == value
    assert resolved.hub_prefix == hub_prefix
    assert not resolved.is_local


def test_default_hub_model_loads_its_pinned_snapshot(monkeypatch):
    """The default short name resolves to the audited commit's snapshot directory —
    wtpsplit-lite's own config loader cannot take a revision."""
    _segmenter, _model, init = _build_segmenter(monkeypatch, model_name="sat-6l-sm")
    revision = resolve_wtpsplit_model("sat-6l-sm").revision
    assert init["name"] == f"/pinned/segment-any-text/sat-6l-sm@{revision}"
    assert init["kwargs"]["hub_prefix"] is None
    assert "from_pretrained_kwargs" not in init["kwargs"]


_CUDA_CHAIN = [("CUDAExecutionProvider", {}), "CPUExecutionProvider"]


def test_segmenter_reports_cpu_when_its_session_dropped_cuda(monkeypatch, caplog):
    """ORT runs the session on CPU when the CUDA provider fails to start; the
    segmenter reports that, not the CUDA it asked for."""
    with caplog.at_level(logging.WARNING, logger="bibr.utils.onnx_providers"):
        _, _, init = _build_segmenter(
            monkeypatch,
            model_name="sat-6l-sm",
            requested_providers=_CUDA_CHAIN,
            session_providers=["CPUExecutionProvider"],
        )

    assert init["reported_device"] == "cpu"
    assert "wtpsplit-sat requested CUDA" in caplog.text


def test_segmenter_reports_cuda_when_its_session_has_it(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger="bibr.utils.onnx_providers"):
        _, _, init = _build_segmenter(
            monkeypatch,
            model_name="sat-6l-sm",
            requested_providers=_CUDA_CHAIN,
            session_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )

    assert init["reported_device"] == "cuda"
    assert "requested CUDA" not in caplog.text


def test_segmenter_cuda_session_frees_unused_arena_memory_after_each_run(monkeypatch):
    """SaT runs its ORT session itself; on CUDA the segmenter wraps that session
    so every run ends with arena shrinkage."""
    _, model, _ = _build_segmenter(
        monkeypatch,
        model_name="sat-6l-sm",
        requested_providers=_CUDA_CHAIN,
        session_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    model.model.ort_session.run(["logits"], {"input_ids": 1})

    [(names, feed, run_options)] = model.opened_session.runs
    assert (names, feed) == (["logits"], {"input_ids": 1})
    assert run_options.get_run_config_entry("memory.enable_memory_arena_shrinkage") == "gpu:0"
    assert model.model.ort_session.get_providers()[0] == "CUDAExecutionProvider"


def test_segmenter_cpu_session_is_left_as_opened(monkeypatch):
    _, model, _ = _build_segmenter(monkeypatch, model_name="sat-6l-sm")

    assert model.model.ort_session is model.opened_session


def test_resolver_preserves_existing_local_directory(tmp_path):
    resolved = resolve_wtpsplit_model(str(tmp_path))

    assert resolved.model_name == str(tmp_path)
    assert resolved.hub_prefix is None
    assert resolved.is_local


def test_resolver_rejects_unsealed_staging_export(tmp_path):
    (tmp_path / "segmenter_staging.json").write_text(
        json.dumps({"status": "unsealed"}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="unsealed"):
        resolve_wtpsplit_model(str(tmp_path))


def test_resolver_accepts_checksum_valid_sealed_bundle(tmp_path):
    _write_sealed_bundle(tmp_path)

    resolved = resolve_wtpsplit_model(str(tmp_path))

    assert resolved.manifest_threshold == pytest.approx(0.25)
    assert resolved.manifest_revision == hashlib.sha256(b"optimized-model").hexdigest()
    assert resolved.manifest_block_size == 256
    assert resolved.manifest_eval_stride == 128


def test_resolver_rejects_empty_manifest_bypass_on_staging_export(tmp_path):
    (tmp_path / "segmenter_staging.json").write_text('{"status":"unsealed"}', encoding="utf-8")
    (tmp_path / "segmenter_manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="missing"):
        resolve_wtpsplit_model(str(tmp_path))


@pytest.mark.parametrize(
    "field",
    [
        "performance_path",
        "release_evidence_path",
        "training_run_path",
        "environment_lock_path",
        "environment_project_path",
        "compat_probe_path",
    ],
)
def test_resolver_requires_complete_release_artifact_contract(tmp_path, field):
    _write_sealed_bundle(tmp_path)
    manifest_path = tmp_path / "segmenter_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop(field)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        resolve_wtpsplit_model(str(tmp_path))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tokenizer_model", "segment-any-text/xlm-roberta-base"),
        ("tokenizer_revision", "0123456789abcdef0123456789abcdef0123456"),
        ("tokenizer_revision", "0123456789ABCDEF0123456789ABCDEF01234567"),
    ],
)
def test_resolver_requires_exact_tokenizer_provenance(tmp_path, field, value):
    _write_sealed_bundle(tmp_path)
    manifest_path = tmp_path / "segmenter_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        resolve_wtpsplit_model(str(tmp_path))


def test_resolver_requires_exact_tokenizer_checksum_inventory(tmp_path):
    _write_sealed_bundle(tmp_path)
    manifest_path = tmp_path / "segmenter_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tokenizer_checksums"]["tokenizer/added_tokens.json"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="tokenizer_checksums"):
        resolve_wtpsplit_model(str(tmp_path))


def test_resolver_rejects_tokenizer_checksum_mismatch(tmp_path):
    _write_sealed_bundle(tmp_path)
    manifest_path = tmp_path / "segmenter_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tokenizer_checksums"]["tokenizer/tokenizer.json"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="tokenizer checksum mismatch"):
        resolve_wtpsplit_model(str(tmp_path))


def test_resolver_rejects_tampered_sealed_bundle(tmp_path):
    _write_sealed_bundle(tmp_path)
    (tmp_path / "model_optimized.onnx").write_bytes(b"tampered")

    with pytest.raises(ValueError, match="checksum"):
        resolve_wtpsplit_model(str(tmp_path))


@pytest.mark.parametrize(
    "windowing",
    [
        None,
        {"block_size": 256},
        {"block_size": 0, "eval_stride": 128},
        {"block_size": 64, "eval_stride": 128},
    ],
)
def test_resolver_rejects_invalid_manifest_windowing(tmp_path, windowing):
    _write_sealed_bundle(tmp_path)
    manifest_path = tmp_path / "segmenter_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if windowing is None:
        manifest.pop("windowing")
    else:
        manifest["windowing"] = windowing
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="windowing"):
        resolve_wtpsplit_model(str(tmp_path))


def test_resolver_rejects_noncanonical_evidence_path(tmp_path):
    _write_sealed_bundle(tmp_path)
    manifest_path = tmp_path / "segmenter_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["metrics_path"] = "evaluation/report.md"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical path"):
        resolve_wtpsplit_model(str(tmp_path))


def test_resolver_rejects_bundle_file_symlink_escape(tmp_path):
    _write_sealed_bundle(tmp_path)
    outside = tmp_path.parent / "outside-metrics.json"
    outside.write_text("{}", encoding="utf-8")
    metrics = tmp_path / "evaluation/metrics.json"
    metrics.unlink()
    metrics.symlink_to(outside)

    with pytest.raises(ValueError, match="symlink|escapes"):
        resolve_wtpsplit_model(str(tmp_path))


@pytest.mark.parametrize(
    "relative",
    ["evaluation/predictions.jsonl", "provenance/audit.parquet", "debug.log"],
)
def test_resolver_rejects_unexpected_or_privacy_unsafe_bundle_file(tmp_path, relative):
    _write_sealed_bundle(tmp_path)
    extra = tmp_path / relative
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_bytes(b"private-or-unexpected")
    manifest_path = tmp_path / "segmenter_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["checksums"][relative] = hashlib.sha256(extra.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected"):
        resolve_wtpsplit_model(str(tmp_path))


def test_resolver_rejects_unexpected_symlink_even_when_broken(tmp_path):
    _write_sealed_bundle(tmp_path)
    (tmp_path / "unexpected-link").symlink_to(tmp_path / "does-not-exist")

    with pytest.raises(ValueError, match="symlink"):
        resolve_wtpsplit_model(str(tmp_path))


def test_complete_local_bundle_uses_its_tokenizer_assets(tmp_path, monkeypatch):
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", None)

    _, _, init = _build_segmenter(monkeypatch, model_name=str(tmp_path))

    assert init["kwargs"]["tokenizer_name_or_path"] == str(tokenizer_dir)


def test_manifestless_legacy_root_tokenizer_remains_explicitly_loadable(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")

    resolved = resolve_wtpsplit_model(str(tmp_path))

    assert resolved.tokenizer_name_or_path == str(tmp_path)


def test_local_bundle_without_tokenizer_json_keeps_default_tokenizer(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "sentencepiece.bpe.model").write_bytes(b"fixture")

    resolved = resolve_wtpsplit_model(str(tmp_path))

    assert resolved.tokenizer_name_or_path is None


def test_constructor_threshold_wins_over_setting_and_manifest(tmp_path, monkeypatch):
    _write_sealed_bundle(tmp_path, threshold=0.25)
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", 0.5)

    segmenter, _, _ = _build_segmenter(monkeypatch, model_name=str(tmp_path), threshold=0.75)

    assert segmenter._threshold == pytest.approx(0.75)
    assert segmenter._threshold_source == "constructor"


def test_setting_threshold_wins_over_local_manifest(tmp_path, monkeypatch):
    _write_sealed_bundle(tmp_path, threshold=0.25)
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", 0.5)

    segmenter, _, _ = _build_segmenter(monkeypatch, model_name=str(tmp_path))

    assert segmenter._threshold == pytest.approx(0.5)
    assert segmenter._threshold_source == "WTPSPLIT_THRESHOLD"


def test_local_manifest_threshold_is_used_when_no_explicit_value(tmp_path, monkeypatch):
    _write_sealed_bundle(tmp_path, threshold=0.25)
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", None)

    segmenter, model, _ = _build_segmenter(monkeypatch, model_name=str(tmp_path))

    assert segmenter._threshold == pytest.approx(0.25)
    assert segmenter._threshold_source == "segmenter_manifest.json"
    assert model.calls == [
        (
            ["This is a warmup sentence. It has two parts."],
            {"threshold": 0.25, "block_size": 256, "stride": 128},
        )
    ]
    assert (
        segmenter._resolved_model.manifest_revision
        == hashlib.sha256(b"optimized-model").hexdigest()
    )


def test_missing_threshold_preserves_wtpsplit_default(tmp_path, monkeypatch):
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", None)

    segmenter, model, _ = _build_segmenter(monkeypatch, model_name=str(tmp_path))

    assert segmenter._threshold is None
    assert segmenter._threshold_source == "wtpsplit default"
    assert model.calls == [(["This is a warmup sentence. It has two parts."], {})]


@pytest.mark.parametrize("threshold", [-0.01, 1.01, math.nan])
def test_constructor_rejects_threshold_outside_unit_interval(tmp_path, monkeypatch, threshold):
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", None)

    with pytest.raises(ValueError, match="threshold"):
        _build_segmenter(monkeypatch, model_name=str(tmp_path), threshold=threshold)


def test_local_manifest_rejects_threshold_outside_unit_interval(tmp_path, monkeypatch):
    _write_sealed_bundle(tmp_path, threshold=1.01)
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", None)

    with pytest.raises(ValueError, match="threshold"):
        _build_segmenter(monkeypatch, model_name=str(tmp_path))


def test_unpinned_hub_model_loads_its_snapshot_not_its_id(monkeypatch):
    """wtpsplit-lite would try a bare Hub id as a cwd path first."""
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", None)

    _, _, init = _build_segmenter(monkeypatch, model_name="scienceverse/bibr-sat-science-en")

    assert init["name"] == "/pinned/scienceverse/bibr-sat-science-en@None"
    assert init["kwargs"]["hub_prefix"] is None
    assert init["kwargs"]["tokenizer_name_or_path"] == "/base-tokenizer"


def test_remote_model_uses_explicit_setting_windowing(monkeypatch):
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", 0.42)
    monkeypatch.setattr(Settings, "WTPSPLIT_BLOCK_SIZE", 256, raising=False)
    monkeypatch.setattr(Settings, "WTPSPLIT_STRIDE", 128, raising=False)

    _, model, _ = _build_segmenter(
        monkeypatch,
        model_name="scienceverse/bibr-sat-science-en",
    )

    assert model.calls == [
        (
            ["This is a warmup sentence. It has two parts."],
            {"threshold": 0.42, "block_size": 256, "stride": 128},
        )
    ]


def test_remote_model_rejects_partial_setting_windowing(monkeypatch):
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", None)
    monkeypatch.setattr(Settings, "WTPSPLIT_BLOCK_SIZE", 256, raising=False)
    monkeypatch.setattr(Settings, "WTPSPLIT_STRIDE", None, raising=False)

    with pytest.raises(ValueError, match="block size and stride"):
        _build_segmenter(
            monkeypatch,
            model_name="scienceverse/bibr-sat-science-en",
        )


def test_threshold_is_passed_to_warmup_and_normal_split_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", None)
    segmenter, model, _ = _build_segmenter(monkeypatch, model_name=str(tmp_path), threshold=0.42)

    assert segmenter._collect_split_result(["First. Second."]) == [["First. Second."]]
    assert model.calls == [
        (["This is a warmup sentence. It has two parts."], {"threshold": 0.42}),
        (["First. Second."], {"threshold": 0.42}),
    ]


def test_collect_split_result_normalizes_non_string_batch_items():
    seg = object.__new__(BaseSentenceSegmenter)
    model = _EchoSplitModel()
    seg.model = model
    seg._threshold = None

    out = seg._collect_split_result([None, b"byte text", 123])  # type: ignore[list-item]

    assert model.seen == ["", "byte text", "123"]
    assert out == [[""], ["byte text"], ["123"]]


def test_collect_split_result_falls_back_only_for_tokenizer_rejected_text():
    seg = object.__new__(BaseSentenceSegmenter)
    model = _FailsOnBadModel()
    seg.model = model
    seg._threshold = None

    out = seg._collect_split_result(["first ok", "bad text. More bad.", "last ok"])

    assert out == [["model:first ok"], ["bad text.", "More bad."], ["model:last ok"]]
    assert model.seen == [
        ["first ok", "bad text. More bad.", "last ok"],
        ["first ok"],
        ["bad text. More bad.", "last ok"],
        ["bad text. More bad."],
        ["last ok"],
    ]


def test_sentences_end_behind_the_full_stops_of_chinese_and_japanese():
    seg = object.__new__(BaseSentenceSegmenter)
    seg.model = _EchoSplitModel()
    seg._threshold = None

    out = seg._collect_split_result(["结果见表1。两组无差异。", "One sentence. And another."])

    assert out == [["结果见表1。", "两组无差异。"], ["One sentence. And another."]]


def test_the_fallback_for_rejected_text_ends_sentences_at_wide_full_stops():
    seg = object.__new__(BaseSentenceSegmenter)
    seg.model = _FailsOnBadModel()
    seg._threshold = None

    assert seg._collect_split_result(["bad 结果。方法。"]) == [["bad 结果。", "方法。"]]


@pytest.mark.parametrize("text", ["評価した．果皮障害度は目視で調べた．", "結果｡考察｡"])
def test_a_short_paragraph_with_two_wide_full_stops_goes_to_the_model(text):
    assert not _is_trivial_single_sentence(text)


def test_segmenter_cpu_session_disables_the_cpu_arena(monkeypatch):
    """CPU-only SaT sessions reach wtpsplit with ort_kwargs disabling ORT's
    CPU arena (which otherwise keeps ~2.8 GB after one paper)."""
    ort = pytest.importorskip("onnxruntime")

    _, _, init = _build_segmenter(monkeypatch, model_name="sat-6l-sm")

    sess_options = init["kwargs"]["ort_kwargs"]["sess_options"]
    assert isinstance(sess_options, ort.SessionOptions)
    assert sess_options.enable_cpu_mem_arena is False


def test_cpu_splitter_reuses_the_cached_graph_where_links_are_refused(monkeypatch, tmp_path):
    """Windows lets only some users make symlinks; the splitter's cached graph needs none."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    import numpy as np
    from wtpsplit_lite import SaT
    from wtpsplit_lite._tokenizer import XLMRobertaTokenizerFast

    from bibr.segmenter_base import _open_sat_with_cache
    from bibr.utils.onnx_providers import cpu_ort_session_options

    def refuse(*args, **kwargs):
        raise OSError("A required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    monkeypatch.setattr(XLMRobertaTokenizerFast, "from_pretrained", lambda *args: "tokenizer")
    cache = tmp_path / "cache"
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(cache))
    monkeypatch.delenv("BIBR_ORT_GRAPH_CACHE", raising=False)
    bundle = tmp_path / "sat-tiny-sm"
    bundle.mkdir()
    (bundle / "config.json").write_text('{"model_type": "xlm-token"}', encoding="utf-8")
    helper, types = onnx.helper, onnx.TensorProto
    graph = helper.make_graph(
        [helper.make_node("Cast", ["input_ids"], ["logits"], to=types.FLOAT)],
        "sat",
        [
            helper.make_tensor_value_info("input_ids", types.INT64, ["b", "s"]),
            helper.make_tensor_value_info("attention_mask", types.FLOAT16, ["b", "s"]),
        ],
        [helper.make_tensor_value_info("logits", types.FLOAT, ["b", "s"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    source = bundle / "model_optimized.onnx"
    onnx.save(model, str(source))
    opened = []
    open_session = ort.InferenceSession

    def record(path, **kwargs):
        opened.append(path)
        return open_session(path, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", record)
    # The INT8 probe would open one more session.
    monkeypatch.setattr("bibr.utils.onnx_providers.cpu_clips_int8_sums", lambda ort: False)
    for _ in range(2):
        model_kwargs = {
            "tokenizer_name_or_path": "unused",
            "ort_kwargs": {"sess_options": cpu_ort_session_options()},
        }
        sat = _open_sat_with_cache(SaT, str(bundle), model_kwargs, ["CPUExecutionProvider"])
        # wtpsplit reads the default threshold from this name.
        assert sat.model_name_or_model == str(bundle)
        assert sat.model.ort_session.get_session_options().enable_cpu_mem_arena is False
        logits = sat.model(np.array([[5, 7]]), np.ones((1, 2)))["logits"]
        assert logits.tolist() == [[5.0, 7.0]]

    (cached,) = cache.iterdir()
    assert opened == [str(source), str(cached), str(cached)]


def test_segmenter_cuda_session_keeps_default_session_options(monkeypatch):
    """CUDA sessions keep the CPU arena default (never disabling it), cap their
    host CPU intra-op threads with spinning off, and only bind the shared CUDA
    env allocator when opted in."""
    _, _, init = _build_segmenter(
        monkeypatch,
        model_name="sat-6l-sm",
        requested_providers=_CUDA_CHAIN,
        session_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    assert "ort_kwargs" in init["kwargs"]
    sess_options = init["kwargs"]["ort_kwargs"]["sess_options"]
    assert sess_options.enable_cpu_mem_arena is True
    assert 1 <= sess_options.intra_op_num_threads <= 2
    assert sess_options.inter_op_num_threads == 1
    assert sess_options.get_session_config_entry("session.intra_op.allow_spinning") == "0"


@pytest.mark.parametrize(
    ("requested", "session_providers", "texts_per_call"),
    [
        (None, ["CPUExecutionProvider"], 1),
        (_CUDA_CHAIN, ["CUDAExecutionProvider", "CPUExecutionProvider"], 32),
        # onnxruntime dropped the CUDA provider it was asked for: a CPU session.
        (_CUDA_CHAIN, ["CPUExecutionProvider"], 1),
    ],
)
def test_segmenter_sizes_its_calls_for_the_provider_its_session_runs_on(
    monkeypatch, requested, session_providers, texts_per_call
):
    """A CPU session splits each text on its own; a CUDA session keeps groups of
    SEGMENTER_SUB_BATCH_SIZE. The session's own provider list decides, not the request."""
    monkeypatch.setattr(Settings, "SEGMENTER_SUB_BATCH_SIZE", 32)
    monkeypatch.setattr(Settings, "SEGMENTER_CPU_SUB_BATCH_SIZE", 1)

    segmenter, _, _ = _build_segmenter(
        monkeypatch,
        model_name="sat-6l-sm",
        requested_providers=requested,
        session_providers=session_providers,
    )

    assert segmenter._sub_batch_size() == texts_per_call


# ORT's constructor failure when the segmenter's CUDA session could not be
# created on a nearly full 8 GB card (an emulated card with a desktop, 15:32:12).
_SESSION_ARENA_OOM = (
    "[ONNXRuntimeError] : 1 : FAIL : Exception during initialization: "
    "/onnxruntime_src/onnxruntime/core/framework/bfc_arena.cc:358 void* "
    "onnxruntime::BFCArena::AllocateRawInternal(size_t, bool, onnxruntime::Stream*) "
    "Failed to allocate memory for requested buffer of size 384003072"
)


def _build_segmenter_whose_cuda_session_fails(monkeypatch, message: str):
    pytest.importorskip(
        "bibr.utils.device",
        reason="segmenter startup needs the 'ml' extra",
        exc_type=ImportError,
    )
    opened: list[dict[str, object]] = []
    init: dict[str, object] = {}

    def fake_sat(name, **kwargs):
        names = [p[0] if isinstance(p, tuple) else p for p in kwargs["ort_providers"]]
        opened.append({"providers": names, "ort_kwargs": kwargs.get("ort_kwargs")})
        if "CUDAExecutionProvider" in names:
            raise RuntimeError(message)
        return _RecordingSplitModel(["CPUExecutionProvider"])

    monkeypatch.setattr("wtpsplit_lite.SaT", fake_sat)
    monkeypatch.setattr(
        "bibr.segmenter_base.materialize_hub_snapshot",
        lambda repo_id, revision: (f"/pinned/{repo_id}@{revision}", None),
    )
    monkeypatch.setattr("bibr.segmenter_base.base_tokenizer_dir", lambda: "/base-tokenizer")
    monkeypatch.setattr(
        "bibr.utils.onnx_providers.get_ort_providers",
        lambda *, enable_cuda=True, **kwargs: (
            list(_CUDA_CHAIN) if enable_cuda else ["CPUExecutionProvider"]
        ),
    )
    monkeypatch.setattr(
        "bibr.utils.device.report_device",
        lambda component, device, **kwargs: init.__setitem__("reported_device", device),
    )
    return opened, init


def test_segmenter_opens_on_the_cpu_when_its_cuda_session_cannot_be_created(monkeypatch, caplog):
    """The whole chunk failed parse_failed ("Sentence segmenter failed to load");
    the segmenter now opens on the CPU, as a single text that does not fit does."""
    ort = pytest.importorskip("onnxruntime")
    opened, init = _build_segmenter_whose_cuda_session_fails(monkeypatch, _SESSION_ARENA_OOM)

    with caplog.at_level(logging.WARNING):
        segmenter = BaseSentenceSegmenter(model_name="sat-6l-sm", use_gpu=True)

    assert [o["providers"] for o in opened] == [
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert segmenter._device == "cpu"
    assert segmenter._cpu_session is True
    assert init["reported_device"] == "cpu"
    assert (
        "SentenceSegmenter (wtpsplit-sat) could not open its CUDA session: GPU out of memory "
        "(RuntimeError); opening it on the CPU"
    ) in caplog.text
    assert "requested CUDA" not in caplog.text
    # The CPU session skips ORT's CPU arena, as every CPU-only SaT session does.
    sess_options = opened[1]["ort_kwargs"]["sess_options"]
    assert isinstance(sess_options, ort.SessionOptions)
    assert sess_options.enable_cpu_mem_arena is False
    assert segmenter._split_batch_with_retry(["One. Two."]) == [["One. Two."]]


def test_segmenter_still_raises_other_session_creation_failures(monkeypatch):
    opened, _ = _build_segmenter_whose_cuda_session_fails(
        monkeypatch, "[ONNXRuntimeError] : 7 : INVALID_PROTOBUF : Load model failed"
    )

    with pytest.raises(RuntimeError, match="INVALID_PROTOBUF"):
        BaseSentenceSegmenter(model_name="sat-6l-sm", use_gpu=True)
    assert len(opened) == 1


def test_split_many_batches_shortest_first_and_keeps_input_order():
    """wtpsplit pads each call to its longest text, so the sub-batches hold texts of similar length;
    the results still come back in the order the texts were given."""
    seg = object.__new__(BaseSentenceSegmenter)
    model = _EchoSplitModel()
    seen: list[list[str]] = []

    def split(batch, **kwargs):
        seen.append(list(batch))
        return [[f"s:{item}"] for item in batch]

    model.split = split  # type: ignore[method-assign]
    seg.model = model
    seg._threshold = None
    seg._settings = SimpleNamespace(SEGMENTER_SUB_BATCH_SIZE=2)
    texts = ["cccc", "a", "bbb", "dd", "ee", "fffffff"]

    out = seg._split_many(texts)

    assert out == [[f"s:{t}"] for t in texts]
    assert seen == [["a", "dd"], ["ee", "bbb"], ["cccc", "fffffff"]]
    assert seg._split_many([]) == []


def _split_many_calls(texts: list[str], *, cpu_session: bool, **settings: int):
    """Run ``_split_many`` on a stub model; return its result and the batch of every call."""
    seg = object.__new__(BaseSentenceSegmenter)
    model = _EchoSplitModel()
    seen: list[list[str]] = []

    def split(batch, **kwargs):
        seen.append(list(batch))
        return [[f"s:{item}"] for item in batch]

    model.split = split  # type: ignore[method-assign]
    seg.model = model
    seg._threshold = None
    seg._cpu_session = cpu_session
    seg._settings = SimpleNamespace(**settings)
    return seg._split_many(texts), seen


def test_split_many_on_a_cpu_session_splits_each_text_on_its_own():
    """wtpsplit pads a call to its longest text. On a CPU each text gets its own call: nothing is
    padded, and a text's sentences do not depend on the texts it arrived with."""
    texts = ["cccc", "a", "bbb", "dd"]

    out, seen = _split_many_calls(
        texts, cpu_session=True, SEGMENTER_SUB_BATCH_SIZE=32, SEGMENTER_CPU_SUB_BATCH_SIZE=1
    )

    assert out == [[f"s:{t}"] for t in texts]
    assert seen == [["a"], ["dd"], ["bbb"], ["cccc"]]


def test_split_many_cpu_sub_batch_size_brings_back_sorted_groups():
    """SEGMENTER_CPU_SUB_BATCH_SIZE above 1 groups a CPU session's texts as before, shortest
    first; SEGMENTER_SUB_BATCH_SIZE plays no part there."""
    texts = ["cccc", "a", "bbb", "dd", "ee", "fffffff"]

    out, seen = _split_many_calls(
        texts, cpu_session=True, SEGMENTER_SUB_BATCH_SIZE=32, SEGMENTER_CPU_SUB_BATCH_SIZE=2
    )

    assert out == [[f"s:{t}"] for t in texts]
    assert seen == [["a", "dd"], ["ee", "bbb"], ["cccc", "fffffff"]]


def test_split_many_on_a_cuda_session_ignores_the_cpu_sub_batch_size():
    texts = ["cccc", "a", "bbb", "dd", "ee"]

    out, seen = _split_many_calls(
        texts, cpu_session=False, SEGMENTER_SUB_BATCH_SIZE=4, SEGMENTER_CPU_SUB_BATCH_SIZE=1
    )

    assert out == [[f"s:{t}"] for t in texts]
    assert seen == [["a", "dd", "ee", "bbb"], ["cccc"]]


def test_cpu_sub_batch_size_is_one_text_by_default_and_at_least_one():
    from pydantic import ValidationError

    from bibr.config import GlobalSettings

    assert GlobalSettings().SEGMENTER_CPU_SUB_BATCH_SIZE == 1
    assert GlobalSettings(SEGMENTER_CPU_SUB_BATCH_SIZE=32).SEGMENTER_CPU_SUB_BATCH_SIZE == 32
    with pytest.raises(ValidationError):
        GlobalSettings(SEGMENTER_CPU_SUB_BATCH_SIZE=0)


def test_pinned_v31_hub_segmenter_applies_calibrated_defaults_and_respects_overrides(monkeypatch):
    monkeypatch.setattr(Settings, "WTPSPLIT_THRESHOLD", None)
    monkeypatch.setattr(Settings, "WTPSPLIT_BLOCK_SIZE", None)
    monkeypatch.setattr(Settings, "WTPSPLIT_STRIDE", None)
    monkeypatch.setattr(Settings, "WTPSPLIT_MODEL_REVISION", None)

    segmenter, _model, _init = _build_segmenter(
        monkeypatch, model_name="scienceverse/bibr-sat-6l-sm-v31"
    )
    assert segmenter._split_kwargs() == {"threshold": 0.85, "block_size": 256, "stride": 128}

    # Explicit constructor threshold + env windowing override the pinned defaults.
    monkeypatch.setattr(Settings, "WTPSPLIT_BLOCK_SIZE", 512)
    monkeypatch.setattr(Settings, "WTPSPLIT_STRIDE", 64)
    overridden, _, _ = _build_segmenter(
        monkeypatch, model_name="scienceverse/bibr-sat-6l-sm-v31", threshold=0.5
    )
    assert overridden._split_kwargs() == {"threshold": 0.5, "block_size": 512, "stride": 64}

    # Upstream sat-6l-sm keeps wtpsplit-lite built-in defaults (no implicit overrides).
    monkeypatch.setattr(Settings, "WTPSPLIT_BLOCK_SIZE", None)
    monkeypatch.setattr(Settings, "WTPSPLIT_STRIDE", None)
    upstream, _, _ = _build_segmenter(monkeypatch, model_name="sat-6l-sm")
    assert upstream._split_kwargs() == {}

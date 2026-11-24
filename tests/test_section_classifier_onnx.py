"""ONNX section classifier parity and runtime max_length tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")

from bibr.structure.section_classifier_common import HeaderContext  # noqa: E402
from bibr.structure.section_classifier_onnx import OnnxSectionClassifierModel  # noqa: E402
from tests import onnx_fixtures as fx  # noqa: E402

FIXTURE_BUNDLE = Path(__file__).parent / "fixtures" / "onnx" / "section" / "onnx"

CONTEXTS = [
    HeaderContext("Methods", "Participants were recruited. " * 5, 0.3, "Introduction", "Results"),
    HeaderContext("Results", "The results of the sleep study.", 0.6, "Methods", "Discussion"),
    HeaderContext("Ethics", "IRB approved.", 0.95, "Discussion", ""),
    HeaderContext("Something unknown", "", 0.5, "", ""),
    ("Introduction", "memory and consciousness"),  # tuple form
]


def _copy_section_bundle(dest: Path) -> Path:
    bundle = dest / "onnx"
    shutil.copytree(FIXTURE_BUNDLE, bundle)
    return bundle


@pytest.fixture
def pair(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("onnx")
    model = fx.tiny_section_model(monkeypatch)
    tok = fx.tiny_tokenizer()
    bundle = fx.export_section_bundle(model, tok, tmp_path)
    return (
        fx.torch_section_classifier(model, tok),
        OnnxSectionClassifierModel(bundle, "cpu"),
        tmp_path,
    )


def test_predictions_match_torch(pair):
    torch_clf, onnx_clf, _ = pair
    a = torch_clf.classify_batch(CONTEXTS, max_length=32)
    b = onnx_clf.classify_batch(CONTEXTS, max_length=32)
    assert len(a) == len(b) == len(CONTEXTS)
    for x, y in zip(a, b, strict=True):
        assert x.canonical_type == y.canonical_type
        assert x.is_top_level == y.is_top_level
        assert abs(x.score - y.score) < 1e-5


def test_single_item_and_lone_surrogates(pair):
    _torch_clf, onnx_clf, _ = pair
    (pred,) = onnx_clf.classify_batch([HeaderContext("Meth\udce9ods", "Body \ud835text")])
    assert pred.canonical_type.value in fx.SECTION_LABELS
    assert 0.0 <= pred.score <= 1.0


def test_loader_selects_onnx_for_local_bundle(pair, monkeypatch):
    _torch_clf, _onnx_clf, root = pair
    from bibr.config import GlobalSettings
    from bibr.structure.section_classifier_common import load_section_classifier

    monkeypatch.setenv("ML_RUNTIME", "auto")
    clf = load_section_classifier(
        str(root), revision="main", device="cpu", settings=GlobalSettings()
    )
    assert isinstance(clf, OnnxSectionClassifierModel)


def test_bundle_whose_tokenizer_forgets_the_separator_is_rejected(pair):
    """The template puts a literal "[SEP]" in the input text.

    A tokenizer.json carrying the specials in its vocabulary but not in
    ``added_tokens`` lowercases and splits that marker, which shifts every
    prediction with nothing raised — so loading such a bundle must fail.
    """
    import json

    from tokenizers import Tokenizer

    from bibr.exceptions import ConfigurationError

    _torch_clf, onnx_clf, _root = pair
    path = onnx_clf.bundle_dir / "tokenizer.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    spec["added_tokens"] = []
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert len(Tokenizer.from_file(str(path)).encode("[SEP]", add_special_tokens=False).ids) > 1

    with pytest.raises(ConfigurationError, match="added special token"):
        OnnxSectionClassifierModel(onnx_clf.bundle_dir, "cpu")


def test_manifest_max_length_honored_in_check_graph_and_default_classify_batch(tmp_path):
    """Non-256 manifest ``max_length`` drives ``check_graph`` and default ``classify_batch``."""
    from bibr.structure.section_classifier_onnx import RUNTIME_MAX_LENGTH

    bundle = _copy_section_bundle(tmp_path)
    manifest_path = bundle / "bibr_onnx.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["max_length"] = 48
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    clf = OnnxSectionClassifierModel(bundle, "cpu")
    assert clf.max_length == 48
    assert RUNTIME_MAX_LENGTH == 256

    seen_shapes: list[tuple[int, int]] = []
    real_session = clf.session

    class _RecordingSession:
        def get_inputs(self):
            return real_session.get_inputs()

        def run(self, output_names, feeds):
            seen_shapes.append(tuple(feeds["input_ids"].shape))
            return real_session.run(output_names, feeds)

    clf.session = _RecordingSession()

    clf.check_graph()
    assert seen_shapes == [(3, 48), (1, 18)]

    seen_shapes.clear()
    long_item = [HeaderContext("Methods", "Participants were recruited. " * 25)]
    clf.classify_batch(long_item)
    assert seen_shapes[-1] == (1, 48)

    # Explicit override still applies, and a subsequent default call restores self.max_length.
    clf.classify_batch(long_item, max_length=12)
    assert seen_shapes[-1] == (1, 12)
    clf.classify_batch(long_item)
    assert seen_shapes[-1] == (1, 48)

    # Shorter manifest max_length (20) also drives cut_short(ids, mask, self.max_length) -> 10.
    manifest["max_length"] = 20
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    clf_short = OnnxSectionClassifierModel(bundle, "cpu")
    short_shapes: list[tuple[int, int]] = []
    real_short_session = clf_short.session

    class _RecordingShortSession:
        def get_inputs(self):
            return real_short_session.get_inputs()

        def run(self, output_names, feeds):
            short_shapes.append(tuple(feeds["input_ids"].shape))
            return real_short_session.run(output_names, feeds)

    clf_short.session = _RecordingShortSession()
    clf_short.check_graph()
    assert short_shapes == [(3, 20), (1, 10)]


def test_missing_and_invalid_manifest_max_length(tmp_path):
    from bibr.exceptions import ConfigurationError
    from bibr.structure.section_classifier_onnx import RUNTIME_MAX_LENGTH

    bundle = _copy_section_bundle(tmp_path)
    manifest_path = bundle / "bibr_onnx.json"
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Omitting max_length falls back to RUNTIME_MAX_LENGTH.
    omitted = dict(base_manifest)
    omitted.pop("max_length", None)
    manifest_path.write_text(json.dumps(omitted), encoding="utf-8")
    clf = OnnxSectionClassifierModel(bundle, "cpu")
    assert clf.max_length == RUNTIME_MAX_LENGTH

    # Invalid values fail loudly with ConfigurationError.
    for bad in (0, -16, "not-an-int", False, 12.5):
        invalid = dict(base_manifest, max_length=bad)
        manifest_path.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ConfigurationError, match="max_length"):
            OnnxSectionClassifierModel(bundle, "cpu")


def test_classify_batch_rejects_non_positive_max_length(tmp_path):
    clf = OnnxSectionClassifierModel(_copy_section_bundle(tmp_path), "cpu")
    with pytest.raises(ValueError, match="max_length must be > 0"):
        clf.classify_batch([HeaderContext("Methods", "Body text.")], max_length=0)
    with pytest.raises(ValueError, match="max_length must be > 0"):
        clf.classify_batch([HeaderContext("Methods", "Body text.")], max_length=-5)


def test_classify_batch_rejects_non_integer_max_length(tmp_path):
    clf = OnnxSectionClassifierModel(_copy_section_bundle(tmp_path), "cpu")
    for bad in (True, False, 12.5, "not-an-int", "32"):
        with pytest.raises(ValueError, match="max_length must be a positive integer"):
            clf.classify_batch([HeaderContext("Methods", "Body text.")], max_length=bad)

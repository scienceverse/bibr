"""The standalone classifier caches honor the settings of each library call."""

from unittest.mock import Mock

import pytest

from bibr.config import MlOptions, snapshot_settings
from bibr.exceptions import ConfigurationError
from bibr.structure import paper_classifier, section_classifier


@pytest.fixture(params=["paper", "section"])
def classifier(request, monkeypatch):
    if request.param == "paper":
        cache = paper_classifier._paper_model_cache
        get_async = paper_classifier._get_paper_model_async
        load_fn = lambda s=None: cache.get(  # noqa: E731
            paper_classifier.paper_classifier_common.load_paper_classifier, s
        )
    else:
        cache = section_classifier._model_cache
        get_async = section_classifier._get_trained_model_async
        load_fn = lambda s=None: cache.get(  # noqa: E731
            section_classifier.section_classifier_common.load_section_classifier, s
        )
    monkeypatch.setattr(cache, "_entry", None)
    loader = Mock(side_effect=lambda _model_id, **_kwargs: object())
    monkeypatch.setattr(
        f"bibr.structure.{request.param}_classifier_common.load_{request.param}_classifier", loader
    )
    return request.param, load_fn, get_async, loader


async def test_disabled_classifier_does_not_mask_the_next_run(classifier):
    family, get, get_async, loader = classifier
    disabled = snapshot_settings()
    setattr(disabled.ml, f"{family}_classifier_model_id", None)
    enabled = snapshot_settings(disabled)
    setattr(enabled.ml, f"{family}_classifier_model_id", "team/model")

    assert get(disabled) is None
    assert await get_async(disabled) is None
    loader.assert_not_called()
    loaded = await get_async(enabled)
    assert loaded is not None
    assert get(enabled) is loaded
    assert await get_async(disabled) is None
    loader.assert_called_once()


@pytest.mark.parametrize("change", ["model_id", "revision", "device", "runtime"])
async def test_load_once_per_configuration(classifier, change):
    family, get, get_async, loader = classifier
    settings = snapshot_settings()
    setattr(settings.ml, f"{family}_classifier_model_id", "team/model")
    setattr(settings.ml, f"{family}_classifier_revision", "v1")
    setattr(settings.ml, f"{family}_classifier_device", "cpu")
    settings.ml.runtime = "auto"

    first = await get_async(settings)
    assert get(snapshot_settings(settings)) is first
    if change == "runtime":
        settings.ml.runtime = "onnx"
    else:
        value = {"model_id": "team/other", "revision": "v2", "device": "cuda"}[change]
        setattr(settings.ml, f"{family}_classifier_{change}", value)
    second = await get_async(settings)
    assert second is not first
    assert get(settings) is second
    assert loader.call_count == 2


async def test_unavailable_default_does_not_hide_an_override(classifier):
    family, get, get_async, loader = classifier
    settings = snapshot_settings()
    for suffix in ("model_id", "revision"):
        field = f"{family}_classifier_{suffix}"
        setattr(settings.ml, field, MlOptions.model_fields[field].default)
    loader.side_effect = [ConfigurationError("missing default"), object()]
    assert await get_async(settings) is None
    assert get(settings) is None
    loader.assert_called_once()
    setattr(settings.ml, f"{family}_classifier_model_id", "team/model")
    assert await get_async(settings) is not None
    assert loader.call_count == 2


def test_sync_hits_skip_inference_lock_and_clear_forces_reload(classifier, monkeypatch):
    from unittest.mock import MagicMock

    family, get, _, loader = classifier
    cache = (
        paper_classifier._paper_model_cache
        if family == "paper"
        else section_classifier._model_cache
    )
    settings = snapshot_settings()
    setattr(settings.ml, f"{family}_classifier_model_id", "team/model")
    setattr(settings.ml, f"{family}_classifier_revision", "v2")
    setattr(settings.ml, f"{family}_classifier_device", "cpu")
    first = get(settings)
    loader.assert_called_once_with("team/model", revision="v2", device="cpu", settings=settings)
    with monkeypatch.context() as patch:
        lock = MagicMock()
        patch.setattr("bibr.structure._classifier_cache.LOCAL_INFERENCE_LOCK", lock)
        assert get(settings) is first
        lock.__enter__.assert_not_called()
    cache.clear()
    assert get(settings) is not first
    assert loader.call_count == 2

"""One lazy classifier per family for callers outside the managed pipeline."""

from __future__ import annotations

import asyncio
import logging
from typing import Generic, Literal, NamedTuple, Protocol, TypeVar

from bibr.config import GlobalSettings, snapshot_settings
from bibr.exceptions import ConfigurationError
from bibr.utils.locks import LOCAL_INFERENCE_LOCK
from bibr.utils.model_overrides import override_load_error

logger = logging.getLogger(__name__)

_Model = TypeVar("_Model")
_ModelCo = TypeVar("_ModelCo", covariant=True)


class _Loader(Protocol[_ModelCo]):
    def __call__(
        self, model_id: str, /, *, revision: str, device: str | None, settings: GlobalSettings
    ) -> _ModelCo: ...


class _Key(NamedTuple):
    model_id: str | None
    revision: str
    device: str | None
    runtime: str


class ClassifierCache(Generic[_Model]):
    """Share a loaded model or fallback only while its configuration matches.

    Keep one entry so switching devices or revisions cannot retain an unbounded
    set of weights. A single assignment publishes the key and result together.
    Managed pipelines own their own classifiers in ClassifierResources.
    """

    def __init__(self, family: Literal["section", "paper"]) -> None:
        self.family = family
        self._entry: tuple[_Key, _Model | None] | None = None

    def clear(self) -> None:
        """Drop a model or cached fallback so the next request retries the load."""
        with LOCAL_INFERENCE_LOCK:
            self._entry = None

    def _key(self, settings: GlobalSettings) -> _Key:
        ml = settings.ml
        if self.family == "section":
            return _Key(
                ml.section_classifier_model_id,
                ml.section_classifier_revision,
                ml.section_classifier_device,
                ml.runtime,
            )
        return _Key(
            ml.paper_classifier_model_id,
            ml.paper_classifier_revision,
            ml.paper_classifier_device,
            ml.runtime,
        )

    async def get_async(
        self, loader: _Loader[_Model], settings: GlobalSettings | None
    ) -> _Model | None:
        effective = settings if settings is not None else snapshot_settings()
        entry = self._entry
        if entry is not None and entry[0] == self._key(effective):
            return entry[1]
        return await asyncio.to_thread(self.get, loader, effective)

    def get(self, loader: _Loader[_Model], settings: GlobalSettings | None) -> _Model | None:
        effective = settings if settings is not None else snapshot_settings()
        key = self._key(effective)
        entry = self._entry
        if entry is not None and entry[0] == key:
            return entry[1]
        # One load even on concurrent misses. Native model loads must also
        # serialize with MPS forwards, so use the shared lock for both.
        with LOCAL_INFERENCE_LOCK:
            if self._entry is not None and self._entry[0] == key:
                return self._entry[1]
            model = None
            if key.model_id:
                logger.info(
                    "Loading trained %s classifier %s@%s (device=%s)",
                    self.family,
                    key.model_id,
                    key.revision,
                    key.device,
                )
                try:
                    model = loader(
                        key.model_id, revision=key.revision, device=key.device, settings=effective
                    )
                except Exception as exc:
                    setting = f"ML_{self.family.upper()}_CLASSIFIER_MODEL_ID"
                    if (strict := override_load_error(effective, setting, exc)) is not None:
                        raise strict from exc
                    if not isinstance(exc, (ImportError, ConfigurationError)):
                        raise
                    logger.warning("Trained %s classifier unavailable (%s)", self.family, exc)
            self._entry = key, model
            return model

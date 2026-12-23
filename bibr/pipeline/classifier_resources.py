"""Managed lifecycle and cross-request batching for local classifiers."""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

from bibr.pipeline.inference_batcher import InferenceBatcher
from bibr.utils.async_tasks import await_owned
from bibr.utils.locks import LOCAL_INFERENCE_LOCK, inference_lock_for
from bibr.utils.model_overrides import (
    is_model_override,
    onnx_bundle_files,
    override_load_error,
    record_model_load,
)

if TYPE_CHECKING:
    from bibr.config import GlobalSettings
    from bibr.structure.paper_classifier_common import (
        PaperClassificationPrediction,
        PaperClassifierItem,
    )
    from bibr.structure.section_classifier_common import HeaderContext, SectionPrediction

logger = logging.getLogger(__name__)
_MIB = 1024 * 1024
_GIB = 1024 * _MIB


class ClassifierState(StrEnum):
    UNCONFIGURED = "unconfigured"
    LOADING = "loading"
    READY = "ready"
    DEGRADED = "degraded"
    FAILED_REQUIRED = "failed_required"
    CLOSED = "closed"


@dataclass(frozen=True)
class ClassifierStatus:
    state: ClassifierState
    device: str | None = None
    error: str | None = None
    peak_vram_bytes: int | None = None
    # FAILED_REQUIRED because an overridden model does not exist (bibr.utils.model_overrides).
    override: bool = False


def choose_classifier_device(
    *,
    explicit_device: str | None,
    memory_mode: str,
    cuda_available: bool,
    free_vram_bytes: int | None,
    total_vram_bytes: int | None,
    managed_vllm_fraction: float,
    estimated_peak_bytes: int,
    safety_reserve_bytes: int,
    placed_vram_bytes: int = 0,
) -> str:
    """Choose CUDA only when classifier and reserve fit after vLLM allocation.

    ``managed_vllm_fraction`` is the share of total VRAM the managed vLLM
    servers of this run claim. ``placed_vram_bytes`` is the estimated
    peak of classifiers already put on the device since ``free_vram_bytes``
    was measured; it comes off the headroom before this model is placed.
    """
    if explicit_device:
        return explicit_device
    if memory_mode == "aggressive" or not cuda_available:
        return "cpu"
    if free_vram_bytes is None or total_vram_bytes is None:
        return "cpu"
    post_vllm_capacity = int(total_vram_bytes * max(0.0, 1.0 - managed_vllm_fraction))
    usable = min(free_vram_bytes, post_vllm_capacity) - safety_reserve_bytes - placed_vram_bytes
    return "cuda" if usable > estimated_peak_bytes else "cpu"


_Item = TypeVar("_Item")
_Prediction = TypeVar("_Prediction")


class _BatchModel(Protocol[_Item, _Prediction]):
    def classify_batch(self, items: list[_Item]) -> list[_Prediction]: ...


_Loader = Callable[[str, str, str], _BatchModel[_Item, _Prediction]]


@dataclass
class _ManagedClassifier(Generic[_Item, _Prediction]):
    name: str
    model_id: str | None
    revision: str
    explicit_device: str | None
    estimated_peak_bytes: int
    batch_size: int
    batch_timeout_ms: float
    loader: _Loader[_Item, _Prediction]
    status: ClassifierStatus = ClassifierStatus(ClassifierState.UNCONFIGURED)
    model: _BatchModel[_Item, _Prediction] | None = None
    batcher: InferenceBatcher[_Item, _Prediction] | None = None
    on_cpu: bool = False

    async def load(
        self, model_id: str, device: str, executor: Callable[[], ThreadPoolExecutor]
    ) -> None:
        model = await asyncio.to_thread(_locked_load, self.loader, model_id, self.revision, device)
        if model is None:
            raise RuntimeError(f"{self.name} classifier loader returned no model")
        from bibr.utils.onnx_providers import enable_cuda_for

        # The device the model got: without a CUDA library, or with the GPU's memory full,
        # its session opens on the CPU, with the INT8 graph.
        self.on_cpu = not enable_cuda_for(getattr(model, "device", None) or device)
        # CPU sessions do not gain throughput from idling to coalesce single items.
        timeout_ms = 0.0 if self.on_cpu else self.batch_timeout_ms
        self.batcher = InferenceBatcher(
            functools.partial(_locked_forward, model),
            self.batch_size,
            timeout_ms,
            f"{self.name}-classifier",
            executor=executor(),
        )
        self.model = model

    def batch_group(self) -> object | None:
        """What the items of one call share, so that a batch holds no other caller's items.

        On a CPU only: its INT8 models scale a batch by the values in it, and an answer could
        depend on the paper that is read at the same time.
        """
        return object() if self.on_cpu else None


if TYPE_CHECKING:
    _Paper = _ManagedClassifier[PaperClassifierItem, PaperClassificationPrediction]
    _Section = _ManagedClassifier[HeaderContext, SectionPrediction]


class ClassifierResources:
    """Own both classifier models, sticky startup state, and micro-batchers."""

    def __init__(
        self,
        settings: GlobalSettings,
        *,
        memory_mode: str,
        managed_vllm_fraction: float,
        cuda_available: bool | None = None,
        free_vram_bytes: int | None = None,
        total_vram_bytes: int | None = None,
        paper_loader: _Loader[PaperClassifierItem, PaperClassificationPrediction] | None = None,
        section_loader: _Loader[HeaderContext, SectionPrediction] | None = None,
    ) -> None:
        self._settings = settings
        self._memory_mode = memory_mode
        self._managed_vllm_fraction = managed_vllm_fraction
        self._cuda_available = cuda_available
        self._free_vram_bytes = free_vram_bytes
        self._total_vram_bytes = total_vram_bytes
        self._required = bool(settings.ml.classifiers_required)
        self._start_lock = asyncio.Lock()
        self._started = False
        self._closed = False
        self._executor: ThreadPoolExecutor | None = None
        self._paper: _Paper = _ManagedClassifier(
            name="paper",
            model_id=settings.ml.paper_classifier_model_id,
            revision=settings.ml.paper_classifier_revision,
            explicit_device=settings.ml.paper_classifier_device,
            estimated_peak_bytes=settings.ml.paper_classifier_estimated_peak_mb * _MIB,
            batch_size=settings.ml.paper_classifier_batch_size,
            batch_timeout_ms=settings.ml.paper_classifier_batch_timeout_ms,
            loader=paper_loader or functools.partial(_load_paper_model, settings=settings),
        )
        self._section: _Section = _ManagedClassifier(
            name="section",
            model_id=settings.ml.section_classifier_model_id,
            revision=settings.ml.section_classifier_revision,
            explicit_device=settings.ml.section_classifier_device,
            estimated_peak_bytes=settings.ml.section_classifier_estimated_peak_mb * _MIB,
            batch_size=settings.ml.section_classifier_batch_size,
            batch_timeout_ms=settings.ml.section_classifier_batch_timeout_ms,
            loader=section_loader or functools.partial(_load_section_model, settings=settings),
        )

    async def start(self) -> None:
        if self._closed:
            raise RuntimeError("classifier resources are closed")
        if self._started:
            self._note_use()
            return
        async with self._start_lock:
            if self._closed:
                raise RuntimeError("classifier resources are closed")
            if self._started:
                self._note_use()
                return
            # A bad batch size is a configuration error, even for an optional
            # classifier. Fail before starting a sibling or allocating a pool.
            for classifier in (self._paper, self._section):
                if classifier.model_id:
                    InferenceBatcher.validate_options(
                        classifier.batch_size, classifier.batch_timeout_ms
                    )
            if self._cuda_available is None:
                (
                    self._cuda_available,
                    self._free_vram_bytes,
                    self._total_vram_bytes,
                ) = await asyncio.to_thread(_cuda_memory_info, self._settings)
            # Free VRAM is measured once, before either model loads, so each
            # model loaded on that device comes off the budget of the next.
            placed = 0
            # Explicitly placed models go first so the automatic pick budgets for them.
            ordered: list[_Paper | _Section] = [self._paper, self._section]
            ordered.sort(key=lambda r: r.explicit_device is None)
            all_cpu = not self._cuda_available and all(
                r.explicit_device in (None, "cpu") for r in ordered
            )
            # A worker thread cannot be interrupted. Finish installing each
            # started model under the lock before a retry or close can enter.
            if all_cpu:
                await await_owned(
                    asyncio.gather(*(self._start_one(r, placed_vram_bytes=0) for r in ordered))
                )
            else:
                for resource in ordered:
                    await await_owned(self._start_one(resource, placed_vram_bytes=placed))
                    if resource.model is not None and _on_measured_device(resource.status.device):
                        placed += resource.estimated_peak_bytes
            self._started = True
        self._note_use()

    def _note_use(self) -> None:
        """Write the loaded overridden classifiers into the run's record."""
        for resource in (self._paper, self._section):
            env = _MODEL_SETTINGS[resource.name]
            if resource.model is None or not is_model_override(self._settings, env):
                continue
            # A torch model has no bundle directory; its record names the setting only.
            bundle_dir = getattr(resource.model, "bundle_dir", None)
            record_model_load(
                self._settings,
                env,
                functools.partial(onnx_bundle_files, bundle_dir)
                if isinstance(bundle_dir, Path)
                else (),
            )

    async def classify_paper(
        self, item: PaperClassifierItem
    ) -> PaperClassificationPrediction | None:
        await self.start()
        if self._paper.batcher is None:
            return None
        return await self._paper.batcher.submit(item, group=self._paper.batch_group())

    async def classify_section(self, item: HeaderContext) -> SectionPrediction | None:
        await self.start()
        if self._section.batcher is None:
            return None
        return await self._section.batcher.submit(item, group=self._section.batch_group())

    async def _classify_many(
        self, resource: _ManagedClassifier[_Item, _Prediction], items: list[_Item]
    ) -> list[_Prediction] | None:
        if not items:
            return None
        await self.start()
        batcher = resource.batcher
        if batcher is None:
            return None
        group = resource.batch_group()
        return await asyncio.gather(*(batcher.submit(item, group=group) for item in items))

    async def classify_papers(
        self, items: list[PaperClassifierItem]
    ) -> list[PaperClassificationPrediction] | None:
        return await self._classify_many(self._paper, items)

    async def classify_sections(self, items: list[HeaderContext]) -> list[SectionPrediction] | None:
        return await self._classify_many(self._section, items)

    @property
    def started(self) -> bool:
        """Whether start() completed, after which status() is sticky until close()."""
        return self._started

    def status(self) -> dict[str, ClassifierStatus]:
        return {"paper": self._paper.status, "section": self._section.status}

    async def close(self) -> None:
        self._closed = True
        # Keep draining both batchers if this caller is cancelled. A concurrent
        # close waits on the same lock until the first teardown finishes.
        await await_owned(self._close())

    async def _close(self) -> None:
        async with self._start_lock:
            for resource in (self._paper, self._section):
                if resource.batcher is not None:
                    await resource.batcher.close()
                    resource.batcher = None
                resource.model = None
                resource.status = ClassifierStatus(ClassifierState.CLOSED, resource.status.device)
            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = None

    async def _start_one(self, resource: _Paper | _Section, *, placed_vram_bytes: int) -> None:
        if resource.status.state is ClassifierState.READY:
            return  # A previous start was cancelled after installing this model.
        if not resource.model_id:
            resource.status = ClassifierStatus(ClassifierState.UNCONFIGURED)
            return
        device = choose_classifier_device(
            explicit_device=resource.explicit_device,
            memory_mode=self._memory_mode,
            cuda_available=bool(self._cuda_available),
            free_vram_bytes=self._free_vram_bytes,
            total_vram_bytes=self._total_vram_bytes,
            managed_vllm_fraction=self._managed_vllm_fraction,
            estimated_peak_bytes=resource.estimated_peak_bytes,
            safety_reserve_bytes=self._settings.ml.classifier_vram_safety_reserve_mb * _MIB,
            placed_vram_bytes=placed_vram_bytes,
        )
        resource.status = ClassifierStatus(ClassifierState.LOADING, device)
        try:
            await resource.load(resource.model_id, device, self._get_executor)
        except Exception as exc:  # noqa: BLE001 - sticky degraded startup state
            env = _MODEL_SETTINGS[resource.name]
            if (strict := override_load_error(self._settings, env, exc)) is not None:
                # An overridden classifier that cannot be loaded stops the run,
                # whatever the reason (bibr.utils.model_overrides); the papers get no
                # verdict, so a resumed batch runs them again.
                resource.status = ClassifierStatus(
                    ClassifierState.FAILED_REQUIRED, device, str(strict)[:500], override=True
                )
                logger.warning("%s classifier load failed: %s", resource.name, strict)
                return
            state = ClassifierState.FAILED_REQUIRED if self._required else ClassifierState.DEGRADED
            resource.status = ClassifierStatus(state, device, _safe_error(exc))
            logger.warning("%s classifier load failed: %s", resource.name, exc)
            return
        peak_vram = _peak_vram_bytes(device)
        resource.status = ClassifierStatus(ClassifierState.READY, device, peak_vram_bytes=peak_vram)

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="classifier-infer"
            )
        return self._executor


_MODEL_SETTINGS = {
    "paper": "ML_PAPER_CLASSIFIER_MODEL_ID",
    "section": "ML_SECTION_CLASSIFIER_MODEL_ID",
}


def _locked_load(
    loader: _Loader[_Item, _Prediction], model_id: str, revision: str, device: str
) -> _BatchModel[_Item, _Prediction]:
    if device == "cpu":
        return loader(model_id, revision, device)
    with LOCAL_INFERENCE_LOCK:
        return loader(model_id, revision, device)


def _locked_forward(
    model: _BatchModel[_Item, _Prediction], items: list[_Item]
) -> list[_Prediction]:
    session = getattr(model, "session", None)
    # ONNX classifier models acquire inference_lock_for(session) tightly around
    # session.run() so CPU tokenization/softmax overlap across requests on CUDA.
    if session is not None:
        return model.classify_batch(items)
    with inference_lock_for(None):
        return model.classify_batch(items)


def _on_measured_device(device: str | None) -> bool:
    """Whether ``device`` is the GPU ``_cuda_memory_info`` measured (the default one)."""
    return device in ("cuda", "cuda:0")


def _safe_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:500]


def _cuda_memory_info(settings=None) -> tuple[bool, int | None, int | None]:
    """Whether CUDA can take a classifier, and the card's free and total bytes.

    onnxruntime's CUDA provider and nvidia-smi answer for an ONNX run: it never
    imports torch (about half a gigabyte of resident memory) to place a model
    torch does not run, and with the gpu extra and no torch it still finds the
    card. torch answers when it will run the classifiers or is loaded already:
    ``ML_RUNTIME=torch``, or an overridden classifier, which may be a torch
    checkpoint, in an install whose onnxruntime has no CUDA provider.
    """
    import sys

    from bibr.utils.onnx_providers import cuda_provider_available

    ml = getattr(settings, "ml", None)
    runtime = getattr(ml, "runtime", "auto")
    if runtime != "torch" and "torch" not in sys.modules:
        if cuda_provider_available():
            from bibr.ocr.registry import managed_gpu_memory

            memory = managed_gpu_memory()
            if memory is None:
                return (True, None, None)
            return (True, int(memory.free_gb * _GIB), int(memory.total_gb * _GIB))
        if runtime == "onnx" or not any(
            is_model_override(settings, env) for env in _MODEL_SETTINGS.values()
        ):
            return (False, None, None)
    try:
        import torch

        if not torch.cuda.is_available():
            return (False, None, None)
        free, total = torch.cuda.mem_get_info()
        return (True, int(free), int(total))
    except (ImportError, RuntimeError):
        return (False, None, None)


def _peak_vram_bytes(device: str) -> int | None:
    if not device.startswith("cuda"):
        return None
    import sys

    # torch counts its own allocations only: nothing to ask it, and no reason
    # to import it, when the model runs on onnxruntime.
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        return int(torch.cuda.max_memory_allocated())
    except RuntimeError:
        return None


def _load_paper_model(
    model_id: str, revision: str, device: str, settings: GlobalSettings | None = None
) -> _BatchModel[PaperClassifierItem, PaperClassificationPrediction]:
    """Load the paper classifier on the runtime ``ML_RUNTIME`` selects (ONNX or torch)."""
    from bibr.structure.paper_classifier_common import load_paper_classifier

    return load_paper_classifier(model_id, revision=revision, device=device, settings=settings)


def _load_section_model(
    model_id: str, revision: str, device: str, settings: GlobalSettings | None = None
) -> _BatchModel[HeaderContext, SectionPrediction]:
    """Load the section classifier on the runtime ``ML_RUNTIME`` selects (ONNX or torch)."""
    from bibr.structure.section_classifier_common import load_section_classifier

    return load_section_classifier(model_id, revision=revision, device=device, settings=settings)

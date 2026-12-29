"""Model lifecycle for the local pipeline.

Owns the lifetime of layout, segmenter, OCR, and LLM-server resources.
``LocalPipeline`` delegates load/unload/preload to this class so that
stages can request resources via ``ctx.resources`` without knowing which
backend is behind each.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import inspect
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from bibr.ocr.registry import CLOUD_VISION_OCR_BACKENDS, TEXT_LAYER_BACKEND
from bibr.utils.async_tasks import await_owned

if TYPE_CHECKING:
    from bibr.clients.llm import LLMClient
    from bibr.config import GlobalSettings
    from bibr.extract.front_role import FrontRoleClassifier
    from bibr.front_tagger.runtime import OnnxFrontTagger
    from bibr.local.layout import LayoutDetector
    from bibr.local.llm import VllmMlxLlmServer
    from bibr.local.segmenter import SentenceSegmenter
    from bibr.local.vllm_share import ManagedLlmVramError
    from bibr.ocr.backend import OcrBackend
    from bibr.ocr.formula_mfr import Pix2TextMfrRecognizer
    from bibr.ocr.profiles import OcrRuntimeIdentity
    from bibr.ocr.registry import OcrBackendCandidate
    from bibr.ocr.table_tsr import TableRecognizer
    from bibr.pipeline.context import RunConfig

logger = logging.getLogger(__name__)


def _make_llm_client(settings: GlobalSettings | None = None):
    if settings is None:
        from bibr.config import snapshot_settings

        settings = snapshot_settings()
    from bibr.clients.llm import LLMClient

    return LLMClient(settings=settings)


def _accepts_positional_arg(callable_obj) -> bool:
    try:
        parameters = inspect.signature(callable_obj).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        or parameter.kind == inspect.Parameter.VAR_POSITIONAL
        for parameter in parameters
    )


def _accepts_keyword(callable_obj, name: str) -> bool:
    try:
        parameters = inspect.signature(callable_obj).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        parameter.name == name or parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _make_settings_aware(callable_obj, settings: GlobalSettings, **kwargs):
    """Call a production constructor with settings while tolerating old fakes."""
    kwargs = {
        name: value
        for name, value in kwargs.items()
        if value is not None and _accepts_keyword(callable_obj, name)
    }
    if _accepts_keyword(callable_obj, "settings"):
        kwargs["settings"] = settings
    return callable_obj(**kwargs)


def _is_sleeping(server: object) -> bool:
    """Return True only when *server* explicitly reports ``sleeping is True``."""
    return getattr(server, "sleeping", False) is True


class ResourceManager:
    """Manages layout, segmenter, OCR engine, and LLM server lifecycle."""

    def __init__(
        self,
        *,
        memory_mode: str = "balanced",
        ocr_backend: str = "paddle",
        ocr_url: str | None = None,
        ocr_model: str | None = None,
        ocr_profile: str | None = None,
        device: str | None = None,
        http_client=None,
        ocr_sem_global=None,
        ocr_breaker=None,
        managed_vllm_fraction: float = 0.0,
        managed_gpu_fraction: float | None = None,
        managed_llm_share_fixed: bool | None = None,
        dedicated_ocr_gpu: bool = False,
        llm_backend: str | None = None,
        settings: GlobalSettings | None = None,
        layout=None,
        segmenter=None,
        layout_factory: Callable | None = None,
        segmenter_factory: Callable | None = None,
        classifier_resources=None,
        owns_models: bool = True,
    ) -> None:
        from bibr.config import snapshot_settings

        self._settings = settings if settings is not None else snapshot_settings()
        self.memory_mode = memory_mode
        # Preserve the original selector and explicit overrides across the
        # lifetime of any concrete candidate it selects. The public fields
        # expose the active candidate after startup for compatibility, so they
        # cannot also be the source of truth for a later automatic restart.
        self._requested_ocr_backend = ocr_backend
        self._requested_ocr_model = ocr_model
        self._requested_ocr_profile = ocr_profile
        # The run's resolved LLM backend ("cloud" for --no-llm; None when the
        # owner does not say): the automatic ``paddle`` OCR chain leaves
        # paddle-vllm out beside a llama.cpp LLM (``automatic_backend_names``).
        self._llm_backend = llm_backend
        self.ocr_backend = ocr_backend
        self.ocr_url = ocr_url
        self.ocr_model = ocr_model
        self.ocr_profile = ocr_profile
        self.ocr_runtime_identity: OcrRuntimeIdentity | None = None
        self.ocr_fallback_reason: str | None = None
        # Why no candidate of the automatic OCR chain can start on this
        # machine, when OCR_FALLBACK_TO_TEXT_LAYER=auto switched the run to
        # the PDF text layer (see check_text_layer_fallback). Kept for the
        # life of these resources: every chunk reads the text layer.
        self.ocr_text_layer_fallback: str | None = None
        self._text_layer_fallback_checked = False
        self.device = device

        self.http_client = http_client
        self.ocr_sem_global = ocr_sem_global
        self.ocr_breaker = ocr_breaker
        self._managed_vllm_fraction = managed_vllm_fraction
        self._dedicated_ocr_gpu = dedicated_ocr_gpu
        # Whether the managed vLLM LLM server starts at exactly that share
        # (the user chose it) or sizes it from the VRAM free at each start,
        # with it as the cap (see ``bibr.local.vllm_share``). None reads the
        # user's choice from the settings; a caller that writes a planned
        # share onto them first passes what the user set.
        if managed_llm_share_fixed is None:
            from bibr.local.vllm_share import llm_share_user_set

            managed_llm_share_fixed = llm_share_user_set(self._settings)
        self._llm_share_fixed = managed_llm_share_fixed
        self._layout_factory = layout_factory
        self._segmenter_factory = segmenter_factory
        # Injected models transfer ownership by default. Embedders sharing
        # models across pipelines can retain their lifecycle explicitly.
        self._owns_models = owns_models

        self._layout: LayoutDetector | None = layout
        self._segmenter: SentenceSegmenter | None = segmenter
        self._front_role: FrontRoleClassifier | None = None
        self._front_role_resolved = False
        self._front_role_lock = threading.Lock()
        self._front_tagger: OnnxFrontTagger | None = None
        self._front_tagger_resolved = False
        self._formula_mfr: Pix2TextMfrRecognizer | None = None
        self._formula_mfr_resolved = False
        self._formula_mfr_lock = threading.Lock()
        self._table_tsr: TableRecognizer | None = None
        self._table_tsr_resolved = False
        self._table_tsr_lock = threading.Lock()
        self._ocr: OcrBackend | None = None
        self._ocr_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._ocr_future: concurrent.futures.Future[OcrBackend] | None = None
        # Set to stop the preload's managed-server startup early (the preload
        # is cancelled or discarded); None when no preload is in flight.
        self._ocr_preload_stop: threading.Event | None = None
        self._ocr_preload_backend: str | None = None
        self._ocr_init_lock = asyncio.Lock()
        self._llm_server: VllmMlxLlmServer | None = None
        self._llm_server_backend: str | None = None
        self._llm_init_lock = asyncio.Lock()
        #: Times bibr released its own GPU models (and a resident OCR server)
        #: in balanced mode because the managed vLLM LLM server's start would
        #: otherwise have been refused (``_release_for_llm_start``).
        self.llm_start_releases = 0
        # Chunks seen by ``llm_start_refusal`` (called once before each
        # chunk's OCR), so a release is logged once per chunk.
        self._chunk_serial = 0
        self._release_logged_chunk = -1
        self._llm_client: LLMClient | None = None
        if classifier_resources is None:
            from bibr.pipeline.classifier_resources import ClassifierResources

            # ``managed_vllm_fraction`` is what the managed vLLM LLM server is
            # launched with; ``managed_gpu_fraction`` is what all the managed
            # vLLM servers this run may start claim (the Paddle OCR one too),
            # which the classifiers must leave free.
            classifier_resources = ClassifierResources(
                self._settings,
                memory_mode=memory_mode,
                managed_vllm_fraction=(
                    managed_vllm_fraction if managed_gpu_fraction is None else managed_gpu_fraction
                ),
            )
        self._classifiers = classifier_resources

    async def start_classifiers(self) -> None:
        """Load this resource manager's owned classifiers once."""
        await self._classifiers.start()

    async def close_classifiers(self) -> None:
        await self._classifiers.close()

    @property
    def classifiers(self):
        return self._classifiers

    # -- Layout --

    def ensure_layout(self) -> None:
        """Load layout detector if not already loaded."""
        if self._layout is not None and getattr(self._layout, "loaded", False):
            return
        if self._layout_factory is not None:
            self._layout = _make_settings_aware(
                self._layout_factory,
                self._settings,
                device=self.device,
            )
            return
        from bibr.layout.registry import create
        from bibr.local import layout as _local_layout  # noqa: F401 — triggers @register

        self._layout = create("local", device=self.device, settings=self._settings)

    def unload_layout(self) -> None:
        """Unload layout detector to free GPU memory."""
        if self._layout is not None and self._layout.loaded and hasattr(self._layout, "unload"):
            self._layout.unload()

    @property
    def layout(self):
        return self._layout

    # -- Segmenter --

    def ensure_segmenter(self) -> None:
        """Load sentence segmenter if not already loaded."""
        if self._segmenter is not None and getattr(self._segmenter, "loaded", False):
            return
        if self._segmenter_factory is not None:
            self._segmenter = _make_settings_aware(
                self._segmenter_factory,
                self._settings,
            )
            return
        from bibr.local import segmenter as _local_segmenter  # noqa: F401 — triggers @register
        from bibr.segmenter.registry import create

        self._segmenter = create("local", settings=self._settings)

    def unload_segmenter(self) -> None:
        """Unload sentence segmenter."""
        if (
            self._segmenter is not None
            and self._segmenter.loaded
            and hasattr(self._segmenter, "unload")
        ):
            self._segmenter.unload()

    @property
    def segmenter(self):
        return self._segmenter

    def unload_ner_parser(self) -> None:
        """Drop the NER reference-parser singleton reference, if one is loaded.

        The parser lives in ``bibr.extract.ref_extractor`` outside the
        layout/segmenter lifecycle, so aggressive mode never unloads it
        without this hook (``PostParseStage`` calls it after post-parse).
        Only the reference is dropped; in-flight holders keep the object
        alive. Reload is lazy on next use.
        """
        from bibr.extract.ref_extractor import unload_ner_parser

        unload_ner_parser()

    async def close_models(self) -> None:
        """Release resident models even when the closed manager stays reachable."""
        models = (self._layout, self._segmenter)
        self._layout = None
        self._segmenter = None
        if self._front_role is not None:
            from bibr.extract.front_role import release_front_role_classifier

            release_front_role_classifier(self._front_role)
        self._front_role = None
        self._front_role_resolved = False
        if (
            self._front_tagger is not None
            and self._owns_models
            and self.memory_mode == "aggressive"
        ):
            # Process-global like the NER parser below, and about half a gigabyte:
            # balanced one-shot chew() calls share the process, and releasing it
            # there would reload it on every file.
            from bibr.front_tagger.runtime import release_front_tagger

            release_front_tagger(self._front_tagger)
        self._front_tagger = None
        self._front_tagger_resolved = False
        if not self._owns_models:
            return
        # The NER parser and statement tagger singletons are process-global rather
        # than owned model objects. Release them in aggressive mode only: balanced
        # one-shot chew() calls share the process, and unloading there would reload
        # them on every file.
        if self.memory_mode == "aggressive":
            self.unload_ner_parser()
            from bibr.extract.ref_models import unload_all_ref_models

            unload_all_ref_models()
            from bibr.statement_tagger.pipeline import release_statement_tagger

            release_statement_tagger()
            from bibr.utils.onnx_tokenizer import clear_tokenizer_cache

            clear_tokenizer_cache()
        for model in models:
            if model is None:
                continue
            try:
                if hasattr(model, "unload"):
                    await await_owned(asyncio.to_thread(model.unload))
                elif hasattr(model, "aclose"):
                    await await_owned(model.aclose())
            except Exception:  # best-effort: one failure cannot retain the other model
                logger.warning("Resident model shutdown failed", exc_info=True)

    # -- Front-role classifier (optional prior for front-matter ownership) --

    def ensure_front_role(self):
        """Return the front-role classifier, loading it on first use.

        ``None`` when disabled (``ML_FRONT_ROLE_MODEL_ID`` unset) or when the
        bundle cannot be loaded — the loader logs once and the pipeline keeps
        going on heuristics alone.
        """
        from bibr.extract.front_role import _note_use, load_front_role_classifier

        if self._front_role_resolved:
            return _note_use(self._settings, self._front_role)
        # Concurrent papers call this from worker threads: one loads, the rest wait.
        with self._front_role_lock:
            if self._front_role_resolved:
                return _note_use(self._settings, self._front_role)
            self._front_role = load_front_role_classifier(self._settings)
            # Pin only a loaded model. The loader caches every definitive miss, so
            # asking again is free, and a load that failed on the network is
            # retried by the next paper instead of being given up for the process.
            self._front_role_resolved = self._front_role is not None
            return self._front_role

    @property
    def front_role(self):
        return self._front_role

    def ensure_front_tagger(self, settings: GlobalSettings | None = None):
        """Return the front-matter tagger, loading it on first use.

        ``settings`` are the run's (default: the manager's own): a standard run
        turns the tagger on for itself, and an XL run on the same manager must
        not get a loaded one. ``None`` when ``ML_FRONT_TAGGER_MODE`` is off or
        the bundle cannot be loaded; an XL run then leaves front matter to the
        LLM.
        """
        settings = settings if settings is not None else self._settings
        if getattr(settings.ml, "front_tagger_mode", "off") == "off":
            return None
        if self._front_tagger_resolved:
            from bibr.front_tagger.runtime import _note_use

            return _note_use(settings, self._front_tagger)
        from bibr.front_tagger.runtime import load_front_tagger

        self._front_tagger = load_front_tagger(settings, device=self.device)
        self._front_tagger_resolved = self._front_tagger is not None
        return self._front_tagger

    def unload_front_tagger(self) -> None:
        """Drop the cached front-matter tagger to reclaim RAM/VRAM."""
        if self._front_tagger is not None:
            from bibr.front_tagger.runtime import release_front_tagger

            release_front_tagger(self._front_tagger)
        self._front_tagger = None
        self._front_tagger_resolved = False

    # -- OCR --

    def check_text_layer_fallback(self) -> str | None:
        """Why the run reads the PDF text layer instead of OCR, or None.

        With ``OCR_FALLBACK_TO_TEXT_LAYER=auto``, the automatic ``paddle``
        backend and no OCR server URL, a machine where no candidate of the
        automatic chain can start (no NVIDIA GPU for vLLM, no llama.cpp, ...;
        :func:`bibr.ocr.registry.automatic_chain_blockers`, the check the
        ``bibr chew`` preflight makes) reads born-digital PDFs from their text
        layer. The check starts nothing and runs once; its answer holds for
        the life of these resources. A runtime that is installed but fails
        to start is not a reason: its files fail as they do without the
        setting, and a resumed batch retries them.
        """
        if self._text_layer_fallback_checked or self.ocr_text_layer_fallback is not None:
            return self.ocr_text_layer_fallback
        self._text_layer_fallback_checked = True
        if (
            getattr(self._settings.ocr, "fallback_to_text_layer", "off") != "auto"
            or self._requested_ocr_backend != "paddle"
            or self.ocr_url
        ):
            return None
        from bibr.ocr.registry import automatic_chain_blockers

        blockers = automatic_chain_blockers(self._settings, llm_backend=self._llm_backend)
        if not blockers:
            return None
        self.ocr_text_layer_fallback = "; ".join(blockers)
        logger.info(
            "No OCR backend can start on this machine (%s). OCR_FALLBACK_TO_TEXT_LAYER=auto: "
            "reading born-digital PDFs from their embedded text layer; scanned PDFs fail.",
            self.ocr_text_layer_fallback,
        )
        return self.ocr_text_layer_fallback

    def _resolve_ocr_candidates(self) -> tuple[OcrBackendCandidate, ...]:
        """Resolve startup candidates, retaining explicit request overrides."""
        from bibr.ocr.profiles import resolve_ocr_profile
        from bibr.ocr.registry import resolve_backend_candidates, resolve_url_backend, url_request

        requested = self._requested_ocr_backend
        if self.ocr_url:
            # A URL names one server: resolve the request (or the configured
            # OCR_BACKEND unless it is a cloud provider, as the runtime
            # identity does) to its HTTP backend before the ``paddle``
            # selector can expand into local runtimes, so the recorded
            # identity is the client that starts.
            requested = resolve_url_backend(
                url_request(requested, self._settings.ocr.backend), self.ocr_url
            )
        candidates = resolve_backend_candidates(
            requested, self._settings, llm_backend=self._llm_backend
        )
        if len(candidates) != 1 or requested == "paddle":
            return candidates
        if candidates[0].backend == TEXT_LAYER_BACKEND:
            # No model runs: a configured model or profile names nothing here.
            return candidates
        candidate = candidates[0]
        if candidate.backend == "serve-http":
            # The registry only knows the configured defaults. Resolve per-run
            # overrides before those defaults can force the wrong server family.
            identity = self._ocr_identity()
            return (replace(candidate, model=identity.model, profile=identity.profile),)
        # A concrete backend is an explicit user choice: preserve its model
        # and profile through construction, identity, cache, and export. The
        # vLLM Paddle endpoint is intentionally addressed by its served alias;
        # The requested model remains the source model_path passed to vLLM.
        model = (
            candidate.model
            if candidate.backend == "paddle-vllm"
            else self._requested_ocr_model or candidate.model
        )
        profile = self._settings.ocr.profile or candidate.profile
        if self._requested_ocr_profile:
            profile = resolve_ocr_profile(
                explicit=self._requested_ocr_profile, backend=candidate.backend, model=model
            ).name
        return (replace(candidate, model=model, profile=profile),)

    def _ocr_identity(self, candidate: OcrBackendCandidate | None = None) -> OcrRuntimeIdentity:
        """Resolve the request or the selected candidate using the cache identity rules."""
        from bibr.ocr.profiles import resolve_ocr_runtime_identity
        from bibr.pipeline.context import RunConfig

        return resolve_ocr_runtime_identity(
            RunConfig(
                ocr_backend=candidate.backend
                if candidate is not None
                else self._requested_ocr_backend,
                ocr_url=self.ocr_url,
                ocr_model=candidate.model if candidate is not None else self._requested_ocr_model,
                ocr_profile=candidate.profile
                if candidate is not None
                else self._requested_ocr_profile,
            ),
            self._settings,
        )

    def _ocr_kwargs(
        self, backend_name: str | None = None, candidate: OcrBackendCandidate | None = None
    ) -> dict:
        """Pack constructor kwargs shared across OCR backends.

        Each backend consumes only the subset it cares about (the rest land
        in ``**_kw`` and are ignored).
        """
        backend_name = backend_name or self._requested_ocr_backend

        kwargs: dict = {
            "base_url": self.ocr_url,
            # Served-model name for HTTP backends. Local engine backends use
            # ``model_path`` and ignore this key via ``**_kw``.
            "model": self._requested_ocr_model,
            "model_path": self._requested_ocr_model,
            "device": self.device,
            "settings": self._settings,
        }
        if backend_name in {
            "glm-http",
            "paddle-http",
            "paddle-vllm",
            "paddle-sglang",
            "paddle-rapid-mlx",
            "paddle-mlx-vlm",
            "serve-http",
        }:
            from bibr.ocr.profiles import resolve_ocr_profile

            identity = self._ocr_identity(candidate)
            kwargs["model"] = identity.model
            kwargs["profile"] = resolve_ocr_profile(
                explicit=identity.profile,
                backend=identity.backend,
                model=identity.model,
                max_tokens=self._settings.ocr.generation_max_tokens,
                temperature=self._settings.ocr.generation_temperature,
            )
            if backend_name in ("paddle-vllm", "paddle-sglang"):
                # Managed Paddle GPU servers load the configured HF model from
                # model_path, while their OpenAI endpoint is addressed by the served alias.
                kwargs["model"] = self._settings.ocr.paddle_served_model
                if candidate is not None and self._requested_ocr_model is None:
                    kwargs["model_path"] = self._settings.ocr.paddle_model
                if self._dedicated_ocr_gpu:
                    kwargs["dedicated_gpu"] = True
        if self._requested_ocr_backend == "serve-http":
            kwargs.update(
                {
                    "http_client": self.http_client,
                    "sem_global": self.ocr_sem_global,
                    "breaker": self.ocr_breaker,
                }
            )
        return kwargs

    def _resolve_ocr_backend_name(self, backend_name: str | None = None) -> str:
        """Validate a backend name, then apply the shared ``ocr_url`` rule.

        The rule (:func:`bibr.ocr.registry.resolve_url_backend`) is the one the
        CLI, ``LocalPipeline`` and the runtime identity use, so the client that
        starts is the backend the cache key and export provenance name.
        """
        backend_name = backend_name or self._requested_ocr_backend
        if backend_name in self._VISION_BACKENDS:
            from bibr.local import ocr_cloud  # noqa: F401 — triggers @register
        elif backend_name == TEXT_LAYER_BACKEND:
            from bibr.ocr import text_layer  # noqa: F401 — triggers @register
        elif backend_name != "serve-http":
            from bibr.local import ocr as _ocr  # noqa: F401 — triggers @register
            from bibr.local import rapid_mlx as _rapid_mlx  # noqa: F401 — triggers @register

            if backend_name == "paddle-vllm":
                from bibr.local import vllm_ocr as _vllm_ocr  # noqa: F401 — triggers @register
                from bibr.ocr.registry import register

                register(_vllm_ocr.PaddleVllmOcrClient)
            elif backend_name == "paddle-sglang":
                from bibr.local import sglang_ocr as _sglang_ocr  # noqa: F401 — triggers @register
                from bibr.ocr.registry import register

                register(_sglang_ocr.PaddleSglangOcrClient)
            elif backend_name == "paddle-mlx-vlm":
                importlib.import_module("bibr.local.mlx_vlm_ocr")

        from bibr.ocr.registry import known_backends, resolve_url_backend

        known = known_backends()
        if backend_name != "serve-http" and backend_name not in known:
            raise ValueError(f"Unknown OCR backend: {backend_name!r}. Known: {known}")

        # The validated name is an explicit request (or a startup candidate
        # ``_resolve_ocr_candidates`` already resolved), so ``url_request``
        # would return it unchanged.
        return resolve_url_backend(backend_name, self.ocr_url)

    _VISION_BACKENDS = CLOUD_VISION_OCR_BACKENDS

    def _create_ocr_client(self, candidate=None):
        """Create an OCR client (blocking — run in thread executor)."""
        candidate = candidate or getattr(self, "_startup_ocr_candidate", None)
        requested_name = candidate.backend if candidate is not None else None
        backend_name = self._resolve_ocr_backend_name(requested_name)
        if backend_name in self._VISION_BACKENDS:
            from bibr.local import ocr_cloud  # noqa: F401 — triggers @register
        elif backend_name == TEXT_LAYER_BACKEND:
            from bibr.ocr import text_layer  # noqa: F401 — triggers @register
        else:
            from bibr.local import ocr as _ocr  # noqa: F401 — triggers @register
            from bibr.local import rapid_mlx as _rapid_mlx  # noqa: F401 — triggers @register

            if backend_name == "paddle-vllm":
                from bibr.local import vllm_ocr as _vllm_ocr  # noqa: F401 — triggers @register
                from bibr.ocr.registry import register

                register(_vllm_ocr.PaddleVllmOcrClient)
            elif backend_name == "paddle-sglang":
                from bibr.local import sglang_ocr as _sglang_ocr  # noqa: F401 — triggers @register
                from bibr.ocr.registry import register

                register(_sglang_ocr.PaddleSglangOcrClient)
            elif backend_name == "paddle-mlx-vlm":
                importlib.import_module("bibr.local.mlx_vlm_ocr")
        from bibr.ocr.registry import create

        kwargs = self._ocr_kwargs(backend_name, candidate)
        stop_event = getattr(self, "_startup_stop_event", None)
        if stop_event is not None:
            # Managed runtimes check it in their startup wait; the others
            # ignore it through ``**_kw``.
            kwargs["stop_event"] = stop_event
        return create(backend_name, **kwargs)

    def _create_ocr_client_for(self, candidate, stop_event: threading.Event | None = None):
        """Construct one candidate while keeping the legacy factory seam stable."""
        self._startup_ocr_candidate = candidate
        self._startup_stop_event = stop_event
        try:
            return self._create_ocr_client()
        finally:
            self._startup_ocr_candidate = None
            self._startup_stop_event = None

    def start_ocr_preload(self) -> None:
        """Start OCR engine initialization in a background thread."""
        if self._ocr is not None and self._ocr.loaded:
            return
        if self._ocr_future is not None:
            return
        candidates = self._resolve_ocr_candidates()
        if not candidates:
            return
        primary = candidates[0]
        if len(candidates) > 1:
            # On an automatic fallback chain (e.g. ``paddle``), only preload
            # the primary candidate when a cheap local preflight confirms its
            # runtime is installed; if readiness still fails in await_ocr(),
            # the loop falls through to candidates[1:].
            from bibr.ocr.registry import local_runtime_unavailable_reason

            if local_runtime_unavailable_reason(primary.backend) is not None:
                return
            if primary.backend == "paddle-mlx-vlm" and importlib.util.find_spec("mlx_vlm") is None:
                return
        if self._llm_server_blocks_ocr(primary.backend):
            # await_ocr stops the LLM server first; a preload would start beside it.
            return
        # Import the backend module on the main thread before submitting to
        # the worker so registration completes before the client factory runs.
        backend_name = self._resolve_ocr_backend_name(primary.backend)
        if backend_name in self._VISION_BACKENDS:
            from bibr.local import ocr_cloud  # noqa: F401 — triggers @register
        else:
            from bibr.local import ocr, rapid_mlx  # noqa: F401 — triggers @register

            if backend_name == "paddle-vllm":
                from bibr.local import vllm_ocr  # noqa: F401 — triggers @register
                from bibr.ocr.registry import register

                register(vllm_ocr.PaddleVllmOcrClient)
            elif backend_name == "paddle-sglang":
                from bibr.local import sglang_ocr  # noqa: F401 — triggers @register
                from bibr.ocr.registry import register

                register(sglang_ocr.PaddleSglangOcrClient)
            elif backend_name == "paddle-mlx-vlm":
                importlib.import_module("bibr.local.mlx_vlm_ocr")
        logger.info("Pre-loading OCR engine in background (%s)...", primary.backend)
        self._ocr_executor = concurrent.futures.ThreadPoolExecutor(1)
        self._ocr_preload_stop = threading.Event()
        self._ocr_preload_backend = primary.backend
        self._ocr_future = self._ocr_executor.submit(
            self._create_ocr_client_for, primary, self._ocr_preload_stop
        )

    async def _shutdown_client(self, client) -> None:
        if client is None or not hasattr(client, "shutdown"):
            return
        result = await asyncio.to_thread(client.shutdown)
        if inspect.isawaitable(result):
            await result

    async def _construct_ocr_candidate(self, candidate):
        """Collect a constructor without losing a late result to cancellation."""
        loop = asyncio.get_running_loop()
        if self._ocr_future is None:
            stop_event = threading.Event()
            return await await_owned(
                loop.run_in_executor(None, self._create_ocr_client_for, candidate, stop_event),
                on_cancel=self._shutdown_client,
                stop_event=stop_event,
            )
        try:
            return await await_owned(
                asyncio.wrap_future(self._ocr_future),
                on_cancel=self._shutdown_client,
                stop_event=self._ocr_preload_stop,
            )
        finally:
            # await_owned has settled the constructor, including cancellation
            # cleanup, before we forget the preload handle.
            self._ocr_future = None
            self._ocr_preload_stop = None
            self._ocr_preload_backend = None
            if self._ocr_executor is not None:
                self._ocr_executor.shutdown(wait=False)
                self._ocr_executor = None

    async def _await_ocr_client_ready(self, client) -> None:
        if not hasattr(client, "wait_for_server"):
            return
        result = client.wait_for_server()
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def _startup_failure_reason(candidate) -> str:
        """Safe, actionable startup diagnostics without exception disclosure."""
        remedies = {
            "paddle-vllm": "install vLLM and verify the Paddle model is available",
            "paddle-sglang": "install SGLang and verify the Paddle model is available",
            "paddle-rapid-mlx": "install rapid-mlx and make its executable available",
            "paddle-mlx-vlm": "install MLX-VLM dependencies and the Paddle model",
            "glm-rapid-mlx": "install rapid-mlx and verify the GLM model is available",
            "glm-llama": "install llama.cpp and verify the GLM GGUF model is available",
        }
        return f"{candidate.backend}: {remedies.get(candidate.backend, 'check local OCR runtime setup')}"

    def _set_ocr_runtime_identity(self, candidate) -> None:
        from bibr.ocr.profiles import OcrRuntimeIdentity, resolve_ocr_profile, text_layer_identity

        if candidate.backend == TEXT_LAYER_BACKEND:
            identity = text_layer_identity()
            self.ocr_backend = identity.backend
            self.ocr_model = identity.model
            self.ocr_profile = None
            self.ocr_runtime_identity = identity
            return
        profile = resolve_ocr_profile(
            explicit=candidate.profile,
            backend=candidate.backend,
            model=candidate.model,
            max_tokens=self._settings.ocr.generation_max_tokens,
            temperature=self._settings.ocr.generation_temperature,
        )
        self.ocr_backend = candidate.backend
        self.ocr_model = candidate.model
        self.ocr_profile = candidate.profile
        self.ocr_runtime_identity = OcrRuntimeIdentity(
            backend=candidate.backend,
            model=candidate.model,
            profile=candidate.profile,
            normalizer_version=profile.normalizer_version,
        )

    async def await_ocr(self) -> None:
        """Wait for background OCR preload, or load on a worker thread.

        Always runs the (blocking) OCR constructor off the event loop, so
        nothing in the async pipeline can stall on engine startup.
        """
        async with self._ocr_init_lock:
            if self._ocr is not None and getattr(self._ocr, "loaded", False):
                if not _is_sleeping(self._ocr):
                    return
                if self._llm_server_blocks_ocr(self.ocr_backend):
                    logger.info(
                        "Suspending the managed %s LLM server to free VRAM for %s OCR",
                        self._llm_server_backend,
                        self.ocr_backend,
                    )
                    await self.suspend_or_close_llm_server()
                wake_up = getattr(self._ocr, "wake_up", None)
                if callable(wake_up) and await asyncio.to_thread(wake_up):
                    return
                await self._shutdown_ocr_locked()
            from bibr.exceptions import UpstreamServiceError

            candidates = self._resolve_ocr_candidates()
            if self._ocr_future is not None and self._ocr_preload_backend is None:
                # Embedder-supplied future without a tagged backend: keep the
                # single-candidate contract. Managed preloads from
                # start_ocr_preload() tag _ocr_preload_backend so fallback to
                # candidates[1:] still runs if candidate 0 fails readiness.
                candidates = candidates[:1]
            failures: list[str] = []
            for candidate in candidates:
                client = None
                published = False
                try:
                    if self._llm_server_blocks_ocr(candidate.backend):
                        from bibr.local.http_runtime import vllm_sleep_mode_enabled

                        if (
                            candidate.backend == "paddle-vllm"
                            and self._llm_server_backend == "vllm"
                            and vllm_sleep_mode_enabled()
                        ):
                            logger.info(
                                "Suspending the managed %s LLM server to free VRAM for %s OCR",
                                self._llm_server_backend,
                                candidate.backend,
                            )
                            await self.suspend_or_close_llm_server()
                        else:
                            logger.info(
                                "Stopping the managed %s LLM server to free VRAM for %s OCR; "
                                "the LLM stage restarts it",
                                self._llm_server_backend,
                                candidate.backend,
                            )
                            await self.close_llm_server()
                    client = await self._construct_ocr_candidate(candidate)
                    if client is None:
                        raise RuntimeError("factory returned no client")
                    try:
                        await self._await_ocr_client_ready(client)
                    except Exception:
                        # Only a backend that owns a cross-request readiness
                        # cooldown publishes its failed instance, so later
                        # requests fail fast on the cooldown instead of
                        # rebuilding and re-polling for the full timeout. A
                        # published instance stays live — it is never shut
                        # down here. Anything else is discarded, never reused
                        # (every OCR client defines wait_for_server, so that
                        # gate cannot tell them apart).
                        if client is not None and getattr(
                            client, "keeps_readiness_cooldown", False
                        ):
                            self._ocr = client
                            published = True
                            try:
                                self._set_ocr_runtime_identity(candidate)
                            except Exception:
                                # Provenance only; never mask the readiness error.
                                logger.warning("OCR runtime identity unavailable", exc_info=True)
                        raise
                except BaseException as exc:  # dispose unpublished clients on cancellation too
                    try:
                        # A published instance stays live for its cooldown —
                        # never shut it down here.
                        if not published:
                            await await_owned(self._shutdown_client(client))
                    except Exception:
                        if not isinstance(exc, Exception):
                            logger.warning(
                                "Server cleanup failed after cancellation", exc_info=True
                            )
                            raise exc from None
                        raise
                    if not isinstance(exc, Exception):
                        raise
                    if len(candidates) == 1:
                        if client is None and isinstance(exc, RuntimeError):
                            raise RuntimeError(
                                f"OCR backend factory for {candidate.backend!r} returned no client"
                            ) from exc
                        raise
                    failures.append(self._startup_failure_reason(candidate))
                    continue
                self._ocr = client
                self._set_ocr_runtime_identity(candidate)
                self.ocr_fallback_reason = "; ".join(failures) or None
                logger.info(
                    "Selected OCR backend %s model %s profile %s%s",
                    candidate.backend,
                    candidate.model,
                    candidate.profile,
                    f" after fallback ({self.ocr_fallback_reason})" if failures else "",
                )
                return
            self.ocr_fallback_reason = "; ".join(failures)[:500]
            raise UpstreamServiceError(
                "ocr",
                f"No OCR startup candidate succeeded: {self.ocr_fallback_reason}",
            )

    async def _drain_ocr_preload(self) -> None:
        """Reclaim a preloaded engine that ``await_ocr`` never came to collect.

        The preload submits the blocking OCR-backend constructor — which spawns
        and health-waits a managed inference subprocess — to an executor, and
        only ``await_ocr``, reached from ``OcrStage``, transfers the result. If
        an earlier stage raises (classically: the layout model OOMs on the GPU
        the preload just claimed), the future is never drained and the
        subprocess outlives the run.
        """
        future, self._ocr_future = self._ocr_future, None
        stop_event, self._ocr_preload_stop = self._ocr_preload_stop, None
        executor, self._ocr_executor = self._ocr_executor, None
        try:
            if future is None:
                return
            future.cancel()
            if stop_event is not None:
                # The result is discarded either way: stop a managed server
                # still starting instead of waiting out its startup timeout.
                stop_event.set()
            client = None
            try:
                client = await asyncio.wrap_future(future)
            except (concurrent.futures.CancelledError, asyncio.CancelledError):
                return
            except Exception as exc:  # noqa: BLE001 - a failed preload has nothing to reclaim
                logger.debug("OCR preload failed before it was collected: %r", exc)
                return
            if client is not None and client is not self._ocr:
                logger.info("Shutting down an OCR engine preloaded but never claimed")
                await self._shutdown_client(client)
        finally:
            if executor is not None:
                executor.shutdown(wait=False)

    async def shutdown_ocr(self) -> None:
        """Shutdown OCR client to free GPU memory."""
        await await_owned(self._shutdown_ocr())

    async def release_ocr_between_chunks(self) -> None:
        """Put a sleep-capable PaddleOCR-VL vLLM server to sleep, else shut down OCR."""
        from bibr.local.http_runtime import vllm_sleep_mode_enabled

        if vllm_sleep_mode_enabled():
            async with self._ocr_init_lock:
                client = self._ocr
                if (
                    client is not None
                    and self.ocr_backend == "paddle-vllm"
                    and hasattr(client, "sleep")
                    and await asyncio.to_thread(client.sleep)
                ):
                    return
        await self.shutdown_ocr()

    async def _shutdown_ocr(self) -> None:
        async with self._ocr_init_lock:
            await self._shutdown_ocr_locked()

    async def _shutdown_ocr_locked(self) -> None:
        await self._drain_ocr_preload()
        client = self._ocr
        try:
            if client is not None and hasattr(client, "shutdown"):
                result = await asyncio.to_thread(client.shutdown)
                if asyncio.iscoroutine(result):
                    await result
        finally:
            # The client and concrete identity form one lifecycle. Clearing
            # them together makes a later startup rerun the original selector
            # instead of pairing new inference with stale cache/provenance.
            self._ocr = None
            self.ocr_runtime_identity = None
            self.ocr_fallback_reason = None
            self.unload_formula_mfr()
            self.unload_table_tsr()

    @property
    def ocr(self):
        return self._ocr

    # -- Display-formula specialist (text-layer mode) --

    def ensure_formula_mfr(self):
        """Lazy-load the ONNX display-formula specialist, or return ``None`` if unavailable."""
        with self._formula_mfr_lock:
            if self._formula_mfr is not None and getattr(self._formula_mfr, "loaded", False):
                return self._formula_mfr
            if self._formula_mfr_resolved:
                return None
            if getattr(self._settings.ocr, "formula_specialist", "auto") == "off":
                self._formula_mfr_resolved = True
                return None
            from bibr.ocr.formula_mfr import (
                MFR_DEFAULT_MODEL_ID,
                MFR_DEFAULT_REVISION,
                Pix2TextMfrRecognizer,
            )
            from bibr.utils.hf_cache import hub_offline

            model_id = getattr(
                self._settings.ocr, "formula_specialist_model_id", MFR_DEFAULT_MODEL_ID
            )
            revision = getattr(
                self._settings.ocr, "formula_specialist_revision", MFR_DEFAULT_REVISION
            )
            max_tokens = getattr(self._settings.ocr, "formula_specialist_max_tokens", 512)
            deterministic_miss = hub_offline() or (
                isinstance(model_id, str)
                and (Path(model_id).is_absolute() or model_id.startswith((".", "/", "\\")))
                and not Path(model_id).exists()
            )
            try:
                rec = Pix2TextMfrRecognizer(
                    model_id=model_id,
                    revision=revision,
                    device=self.device,
                    max_tokens=max_tokens,
                )
            except Exception as exc:  # noqa: BLE001 — degrade gracefully to plain text
                logger.warning(
                    "Display formula specialist initialization failed (%s); "
                    "falling back to text-layer plain formulas",
                    exc,
                )
                if deterministic_miss:
                    self._formula_mfr_resolved = True
                return None
            if not rec.loaded:
                if deterministic_miss:
                    self._formula_mfr_resolved = True
                return None
            self._formula_mfr = rec
            self._formula_mfr_resolved = True
            return self._formula_mfr

    def unload_formula_mfr(self) -> None:
        """Unload the display-formula specialist sessions and release memory."""
        with self._formula_mfr_lock:
            rec = self._formula_mfr
            self._formula_mfr = None
            self._formula_mfr_resolved = False
        if rec is not None and hasattr(rec, "unload"):
            rec.unload()

    @property
    def formula_mfr(self):
        return self._formula_mfr

    # -- Table-structure specialist (text-layer mode) --

    def ensure_table_tsr(self):
        """Lazy-load the ONNX table-structure specialist, or return ``None`` if unavailable."""
        with self._table_tsr_lock:
            if self._table_tsr is not None and getattr(self._table_tsr, "loaded", False):
                return self._table_tsr
            if self._table_tsr_resolved:
                return None
            if getattr(self._settings.ocr, "table_specialist", "auto") == "off":
                self._table_tsr_resolved = True
                return None
            from bibr.ocr.table_tsr import (
                TSR_DEFAULT_MODEL_ID,
                TSR_DEFAULT_REVISION,
                TableRecognizer,
            )
            from bibr.utils.hf_cache import hub_offline

            model_id = getattr(
                self._settings.ocr, "table_specialist_model_id", TSR_DEFAULT_MODEL_ID
            )
            revision = getattr(
                self._settings.ocr, "table_specialist_revision", TSR_DEFAULT_REVISION
            )
            deterministic_miss = hub_offline() or (
                isinstance(model_id, str)
                and (Path(model_id).is_absolute() or model_id.startswith((".", "/", "\\")))
                and not Path(model_id).exists()
            )
            try:
                rec = TableRecognizer(
                    model_id=model_id,
                    revision=revision,
                    device=self.device,
                )
            except Exception as exc:  # noqa: BLE001 — degrade gracefully to text-layer tables
                logger.warning(
                    "Table structure specialist initialization failed (%s); "
                    "falling back to text-layer table rebuilder",
                    exc,
                )
                if deterministic_miss:
                    self._table_tsr_resolved = True
                return None
            if not rec.loaded:
                if deterministic_miss:
                    self._table_tsr_resolved = True
                return None
            self._table_tsr = rec
            self._table_tsr_resolved = True
            return self._table_tsr

    def unload_table_tsr(self) -> None:
        """Unload the table-structure specialist session and release memory."""
        with self._table_tsr_lock:
            rec = self._table_tsr
            self._table_tsr = None
            self._table_tsr_resolved = False
        if rec is not None and hasattr(rec, "unload"):
            rec.unload()

    @property
    def table_tsr(self):
        return self._table_tsr

    def preload_standard_models(
        self, *, config: RunConfig | None = None, text_layer_route: bool = False
    ) -> None:
        """Warm the local models used by the deployment's default request.

        Optional models remain lazy when they are only used by a request override
        or as a fallback. A failed preload leaves first-use error handling intact.
        """
        if self.memory_mode == "aggressive":
            return
        from bibr.pipeline.context import RunConfig
        from bibr.run_mode import resolve_mode

        if config is None:
            config = RunConfig(mode=resolve_mode(self._settings, backend=self._llm_backend))
        if config.no_llm:
            return

        settings = config.effective_settings(self._settings)
        _, parser = config.reference_strategies(settings)

        def load_statement_tagger():
            from bibr.statement_tagger.pipeline import get_statement_tagger

            return get_statement_tagger(settings)

        def load_ner_parser():
            from bibr.extract.ref_extractor import _get_ner_parser

            return _get_ner_parser(settings=settings, memory_mode=self.memory_mode)

        loaders: list[tuple[str, Callable[[], object]]] = []
        if settings.ml.front_tagger_mode != "off":
            loaders.append(("front_tagger", lambda: self.ensure_front_tagger(settings)))
        loaders.append(("statement_tagger", load_statement_tagger))
        if parser == "ner":
            loaders.append(("ner_ref_parser", load_ner_parser))
        if text_layer_route:
            loaders.append(("formula_mfr", self.ensure_formula_mfr))
            loaders.append(("table_tsr", self.ensure_table_tsr))

        for label, fn in loaders:
            try:
                fn()
            except Exception:  # noqa: BLE001 — preload is strictly best-effort
                logger.debug("Serve preload skipped %s", label, exc_info=True)

    # -- LLM server (vllm-mlx on Apple Silicon, vllm on Linux/CUDA) --

    def _vllm_shares_overcommit(self) -> bool:
        """Whether the managed vLLM LLM and PaddleOCR-VL servers cannot run together.

        Each vLLM server claims a fixed share of total VRAM when it starts and
        refuses to start while less is free, and bibr's own GPU sessions stay
        on the card between chunks. So unless both shares plus
        ``MANAGED_VLLM_ONNX_RESERVE_GB`` fit, the one starting must stop the
        other. The default 0.85 beside PaddleOCR-VL's ~5 GB does not fit on
        cards up to 64 GB; ``LocalPipeline`` plans a smaller LLM cap that does
        where the card has the room (``bibr.local.vllm_share.resident_llm_cap``).
        """
        from bibr.ocr.registry import managed_vllm_shares_fit, paddle_vllm_gpu_memory_utilization

        llm_share = self._managed_vllm_fraction or self._settings.llm.local_mem_fraction
        return not managed_vllm_shares_fit(llm_share, paddle_vllm_gpu_memory_utilization())

    def _starts_managed_paddle_vllm(self) -> bool:
        """Whether this run's OCR is, or may resolve to, a managed paddle-vllm server.

        The OCR backend once one was constructed, else the requested one; the
        automatic ``paddle`` chain lists paddle-vllm only on hardware that can
        run it. An OCR URL names someone else's server.
        """
        if self.ocr_url:
            return False
        from bibr.ocr.registry import requests_managed_paddle_vllm

        return requests_managed_paddle_vllm(self.ocr_backend, llm_backend=self._llm_backend)

    def _llm_swaps_with_ocr(self) -> bool:
        """Whether a managed PaddleOCR-VL server takes turns with the vLLM LLM server.

        Only then does the LLM restart every chunk beside bibr's grown GPU
        sessions, so a start short of the model's floor may be squeezed to it,
        leaving them ``LLM_ONNX_MIN_HEADROOM_GB`` for that chunk. With any
        other OCR (an OCR URL, cloud OCR, GLM-OCR, or shares planned to fit
        side by side) the LLM stays up for the run, usually from the first
        chunk on, before bibr's sessions have grown: its share always leaves
        them ``MANAGED_VLLM_ONNX_RESERVE_GB`` less what they hold, and a start
        that cannot is refused (``bibr.local.vllm_share``).
        """
        return self._starts_managed_paddle_vllm() and self._vllm_shares_overcommit()

    def _llm_server_blocks_ocr(self, ocr_backend: str) -> bool:
        """Whether starting ``ocr_backend`` must first stop the managed LLM server.

        The LLM server outlives a chunk while a balanced run tears OCR down
        after each one, so a later chunk's ``paddle-vllm`` restart found the
        LLM still holding its share: explicit ``paddle-vllm`` failed every file
        and the automatic chain fell back to GLM mid-batch. A managed llama.cpp
        LLM server outlives the chunk the same way, and on a small card the
        next chunk's GLM-OCR llama.cpp server started beside it could not
        allocate its compute buffer and failed every page (an emulated 8 GB
        card with a desktop on it, from the second chunk on), so it stops
        in the aggressive memory mode, and in any other when the memory free
        then cannot also hold GLM-OCR (``_llama_cpp_llm_blocks_glm_ocr``).
        """
        if _is_sleeping(self._llm_server):
            return False
        if ocr_backend == "glm-llama" and self._llm_server_backend == "llama-cpp":
            return self._llama_cpp_llm_blocks_glm_ocr()
        if self._llm_server_backend in {"vllm-mlx", "rapid-mlx"} and ocr_backend in {
            "paddle-mlx-vlm",
            "paddle-rapid-mlx",
            "glm-rapid-mlx",
            "glm-mlx",
        }:
            # On Apple Silicon unified memory, OCR is torn down between chunks
            # in balanced/aggressive modes, so chunk 2+ must stop the resident
            # MLX LLM server before starting MLX OCR to avoid double allocation.
            return self.memory_mode != "keep_all"
        return (
            ocr_backend == "paddle-vllm"
            and self._llm_server_backend == "vllm"
            and self._vllm_shares_overcommit()
        )

    def _llama_cpp_llm_blocks_glm_ocr(self) -> bool:
        """Whether a managed GLM-OCR start needs the llama.cpp LLM server's memory.

        The aggressive memory mode, which bibr picks for CUDA cards below
        12 GB whose LLM server it manages, always stops it. Beside a resident
        LLM, an emulated 10 GB card with a 0.5 GiB desktop left bibr about
        1.97 GiB for its own GPU sessions while OCR ran, against their
        aggressive-mode peak of about 3.1 GiB, and the layout model split its
        batches on running out of memory 75 times. Stopping costs no measured
        speed: on the same 48 papers that card ran 148.2 papers an hour with
        the LLM resident, and an emulated 8 GB card that stopped it before
        every chunk's OCR after the first ran 149.5, with 26 layout splits
        (each restart read the GGUF from a warm page cache). The rule covers
        Windows 10–11 GB cards, pre-Ampere 11 GB cards, ``--llm llama-cpp``
        below 12 GB and any run that sets the aggressive mode itself
        (``--memory aggressive`` or ``PIPELINE_MEMORY_MODE=aggressive``, on a
        card of any size), which kept the LLM resident whenever the
        free-memory rule below allowed it; 6–9 GB cards already stopped it in
        every measured chunk after the first.

        Any other mode stops it when less is free than GLM-OCR holds
        (``GLM_LLAMA_OCR_VRAM_GB``) plus the minimum room bibr keeps for its
        own GPU sessions (``LLM_ONNX_MIN_HEADROOM_GB``), and keeps it with no
        reading of the card (no NVIDIA GPU visible to nvidia-smi). An OCR URL
        names someone else's server, which bibr does not start.
        """
        if self.ocr_url:
            return False
        if self.memory_mode == "aggressive":
            return True
        from bibr.local.vllm_share import LLM_ONNX_MIN_HEADROOM_GB
        from bibr.ocr.registry import GLM_LLAMA_OCR_VRAM_GB, managed_gpu_memory

        reading = managed_gpu_memory()
        if reading is None:
            return False
        return reading.free_gb < GLM_LLAMA_OCR_VRAM_GB + LLM_ONNX_MIN_HEADROOM_GB

    async def llm_start_refusal(self, backend: str) -> ManagedLlmVramError | None:
        """The refusal the managed vLLM LLM server's next start is sure to meet, if any.

        Checked before a chunk's OCR. The start comes after OCR, and on the
        swap path PaddleOCR-VL has stopped by then, so the memory free at the
        start is about what is free now, or less: bibr's own GPU sessions only
        grow within a chunk, and the room a start leaves them is their reserve
        less what they hold, so their growth cannot raise the budget. So when
        what is free now cannot meet the model's floor beside that room (or,
        on the swap path only, beside the minimum room), the start would raise
        ``ManagedLlmVramError``, and the chunk's OCR is skipped. That error is
        returned (raised, so it carries a traceback) to fail the chunk exactly
        as the start would; ``None`` means the chunk goes ahead. Read again
        before every chunk, since memory that other processes held can come
        back.

        No prediction (``None``) when the share is the user's (it is launched
        as given), when the LLM server is up (it is reused, or restarted after
        OCR from memory not free now), while an OCR preload is in flight, when
        an OCR engine that holds GPU memory is resident (it may be stopped
        before the start), or when a server already listens on the LLM
        server's port. The start's own check decides that
        (``vllm_llm.reuses_running_server``): a server for the model, one a
        sibling pipeline in this process started included, is reused before
        any share is sized, however little memory is free, and any other
        listener fails the start with its own error.

        In balanced mode a predicted refusal first releases what aggressive
        mode would (``_release_for_llm_start``) and reads the card again; only
        a start still short is refused. The start does the same, since from
        the second chunk the LLM server is up at this check.
        """
        self._chunk_serial += 1
        if backend != "vllm" or self._llm_share_fixed or self._llm_server is not None:
            return None
        if self._ocr_future is not None:
            return None
        if self._ocr is not None:
            from bibr.pipeline.stages.ocr import REMOTE_OCR_BACKENDS

            if not (self.ocr_url or self.ocr_backend in REMOTE_OCR_BACKENDS):
                return None
        if await self._reuses_llm_server():
            return None
        refusal = await self._llm_start_refusal_now()
        if refusal is not None and await self._release_for_llm_start(refusal):
            refusal = await self._llm_start_refusal_now()
        return refusal

    async def _reuses_llm_server(self) -> bool:
        """Whether the managed vLLM LLM start would reuse a server already listening.

        True when the check itself fails too: the start then reports it.
        """
        from bibr.exceptions import UpstreamServiceError
        from bibr.local import vllm_llm, vllm_share

        model = vllm_share.managed_llm_model(self._settings)
        try:
            return await asyncio.to_thread(
                vllm_llm.reuses_running_server, model, self._settings.llm.vllm_port
            )
        except UpstreamServiceError:
            return True

    async def _llm_start_refusal_now(self) -> ManagedLlmVramError | None:
        """The refusal a managed vLLM LLM start would meet with the memory free now."""
        from bibr.local import vllm_share
        from bibr.ocr import registry

        reading = await asyncio.to_thread(
            vllm_share.settled_gpu_memory, registry.managed_gpu_memory, wait=time.sleep
        )
        if reading is None:
            return None
        try:
            vllm_share.managed_llm_share(
                reading,
                self._settings,
                vllm_share.managed_llm_model(self._settings),
                cap=self._managed_vllm_fraction or self._settings.llm.local_mem_fraction,
                swaps_with_ocr=self._llm_swaps_with_ocr(),
            )
        except vllm_share.ManagedLlmVramError as exc:
            return exc
        return None

    async def _release_for_llm_start(self, refusal: ManagedLlmVramError) -> bool:
        """In balanced mode, release what aggressive mode would before a refused start.

        That is bibr's own GPU models (the layout detector, the sentence
        segmenter and the NER reference parser, each reloaded when next
        needed) and a resident local OCR server. The paper and section
        classifiers are left alone: with a managed vLLM LLM server they stay
        off the GPU's managed share anyway. Returns whether anything was
        released, so the caller reads the free memory again. Only the
        balanced mode does this: aggressive mode has released them already,
        and ``keep_all`` keeps them by definition.
        """
        if self.memory_mode != "balanced":
            return False
        released: list[str] = []
        layout = self._layout
        if layout is not None and getattr(layout, "loaded", False) and hasattr(layout, "unload"):
            await asyncio.to_thread(layout.unload)
            released.append("layout")
        segmenter = self._segmenter
        if (
            segmenter is not None
            and getattr(segmenter, "loaded", False)
            and hasattr(segmenter, "unload")
        ):
            await asyncio.to_thread(segmenter.unload)
            released.append("sentence segmenter")
        from bibr.extract.ref_extractor import ner_parser_loaded

        if ner_parser_loaded():
            self.unload_ner_parser()
            released.append("NER reference parser")
        if self._front_tagger is not None:
            self.unload_front_tagger()
            released.append("front-matter tagger")
        from bibr.statement_tagger.pipeline import (
            release_statement_tagger,
            statement_tagger_loaded,
        )

        if statement_tagger_loaded():
            release_statement_tagger()
            released.append("statement tagger")
        if self._ocr is not None or self._ocr_future is not None:
            from bibr.pipeline.stages.ocr import REMOTE_OCR_BACKENDS

            if not (self.ocr_url or self.ocr_backend in REMOTE_OCR_BACKENDS):
                await self.shutdown_ocr()
                released.append(f"OCR server ({self.ocr_backend})")
        if not released:
            return False
        self.llm_start_releases += 1
        level = logging.DEBUG
        if self._release_logged_chunk != self._chunk_serial:
            self._release_logged_chunk = self._chunk_serial
            level = logging.WARNING
        logger.log(
            level,
            "Released %s before the managed vLLM LLM server start (release %d): %s",
            ", ".join(released),
            self.llm_start_releases,
            refusal,
        )
        return True

    async def _construct_llm_server(self, factory):
        """Run *factory(stop_event)* off the loop; cancellation sets the event."""
        stop_event = threading.Event()
        return await await_owned(
            asyncio.get_running_loop().run_in_executor(None, factory, stop_event),
            on_cancel=self._shutdown_client,
            stop_event=stop_event,
        )

    async def start_llm_server(self, backend: str) -> None:
        """Start local LLM server if backend requires one (idempotent).

        A managed server binds the pipeline's fixed port and is long-lived:
        ``process_chunk`` reuses it across chunks and never tears it down
        (only a ``paddle-vllm`` OCR start that cannot fit beside it stops it,
        see ``_llm_server_blocks_ocr``). Re-invoking for an already-running
        server would spawn a second subprocess that fails to bind the port —
        hard-failing every file in later chunks — so no-op when a server is
        already up.
        """
        if (
            backend == "vllm"
            and (self._llm_server is None or _is_sleeping(self._llm_server))
            and self._ocr is not None
            and self.ocr_backend == "paddle-vllm"
            and not _is_sleeping(self._ocr)
            and self._vllm_shares_overcommit()
        ):
            # OCR kept resident (keep_all, OCR_UNLOAD_BETWEEN_CHUNKS=never)
            # holds its share, and vLLM would refuse to start beside it. Done
            # outside the LLM lock: await_ocr takes the locks the other way.
            from bibr.local.http_runtime import vllm_sleep_mode_enabled

            if vllm_sleep_mode_enabled():
                logger.info("Suspending PaddleOCR-VL vLLM to free VRAM for the vLLM LLM server")
                await self.release_ocr_between_chunks()
            else:
                logger.info("Stopping PaddleOCR-VL vLLM to free VRAM for the vLLM LLM server")
                await self.shutdown_ocr()
        if (
            backend == "vllm"
            and self._llm_server is None
            and self.memory_mode == "balanced"
            and not self._llm_share_fixed
            and not await self._reuses_llm_server()
        ):
            # bibr's own GPU models grow over a batch; when what they hold
            # would leave the start short, release them as aggressive mode
            # does, then start (the start's own check decides). Outside the
            # LLM lock, like the OCR stop above.
            refusal = await self._llm_start_refusal_now()
            if refusal is not None:
                await self._release_for_llm_start(refusal)
        async with self._llm_init_lock:
            if self._llm_server is not None:
                if not _is_sleeping(self._llm_server):
                    return
                wake_up = getattr(self._llm_server, "wake_up", None)
                if callable(wake_up) and await asyncio.to_thread(wake_up):
                    self._llm_server.configure_llm_client()
                    return
                await asyncio.to_thread(self.shutdown_llm_server)
            server = None
            if backend == "vllm-mlx":
                from bibr.local.llm import VllmMlxLlmServer

                server = await self._construct_llm_server(
                    lambda stop: _make_settings_aware(
                        VllmMlxLlmServer, self._settings, stop_event=stop
                    ),
                )
            elif backend == "rapid-mlx":
                import bibr.local.rapid_mlx as rapid_mlx

                server = await self._construct_llm_server(
                    lambda stop: _make_settings_aware(
                        rapid_mlx.RapidMlxLlmServer, self._settings, stop_event=stop
                    ),
                )
            elif backend == "vllm":
                # Module (not class) import so tests can monkeypatch the symbol.
                import bibr.local.vllm_llm as vllm_llm

                # Unless the user set the share, it is sized at every start
                # from the VRAM free then: bibr's own GPU sessions grow over a
                # batch, and a restart at the fixed 0.85 beside them ran out
                # of memory in CUDA graph capture after its startup check.
                # Whether it swaps with PaddleOCR-VL also decides the automatic
                # speculative decoding choice, so it is passed either way.
                share_from_free = not self._llm_share_fixed
                swaps_with_ocr = self._llm_swaps_with_ocr()
                server = await self._construct_llm_server(
                    lambda stop: _make_settings_aware(
                        vllm_llm.VllmLlmServer,
                        self._settings,
                        mem_fraction=self._managed_vllm_fraction or None,
                        stop_event=stop,
                        share_from_free_memory=share_from_free,
                        swaps_with_ocr=swaps_with_ocr,
                    ),
                )
            elif backend == "llama-cpp":
                from bibr.local.llama_cpp import LlamaCppLlmServer

                server = await self._construct_llm_server(
                    lambda stop: _make_settings_aware(
                        LlamaCppLlmServer, self._settings, stop_event=stop
                    ),
                )
            elif backend == "llmster":
                from bibr.local.llmster import LlmsterLlmServer

                server = await self._construct_llm_server(
                    # No startup wait loop: `lms` commands carry their own timeout.
                    lambda _stop: _make_settings_aware(LlmsterLlmServer, self._settings),
                )

            if server is None:
                return
            try:
                server.configure_llm_client()
            except Exception:
                server.shutdown()
                raise
            self._llm_server = server
            self._llm_server_backend = backend

    def shutdown_llm_server(self) -> None:
        """Synchronous finalizer; async owners should use close_llm_server."""
        if self._llm_server is None:
            return
        server, self._llm_server = self._llm_server, None
        self._llm_server_backend = None
        server.shutdown()

    async def suspend_or_close_llm_server(self) -> None:
        """Sleep a sleep-capable vLLM LLM server between chunks, else close it."""
        from bibr.local.http_runtime import vllm_sleep_mode_enabled

        if vllm_sleep_mode_enabled():
            async with self._llm_init_lock:
                server = self._llm_server
                if (
                    server is not None
                    and self._llm_server_backend == "vllm"
                    and hasattr(server, "sleep")
                    and await asyncio.to_thread(server.sleep)
                ):
                    return
        await self.close_llm_server()

    async def close_llm_server(self) -> None:
        """Wait for startup before shutdown so close cannot miss a late server."""

        async def close() -> None:
            async with self._llm_init_lock:
                await asyncio.to_thread(self.shutdown_llm_server)

        await await_owned(close())

    @property
    def llm_client(self):
        """Lazy-initialized LLMClient shared across the pipeline run."""
        if self._llm_client is None:
            if _accepts_positional_arg(_make_llm_client):
                self._llm_client = _make_llm_client(self._settings)
            else:
                self._llm_client = _make_llm_client()
        return self._llm_client

    async def close_llm_client(self) -> None:
        """Close the shared LLMClient (idempotent)."""
        if self._llm_client is None:
            return
        try:
            await self._llm_client.close()
        except Exception as exc:
            logger.warning("LLMClient.close failed: %s", exc)
        self._llm_client = None

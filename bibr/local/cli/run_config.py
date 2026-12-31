"""Resolve ``chew`` CLI args into a concrete pipeline run configuration."""

import os
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from bibr.local.cli.parser import normalize_ocr_backend
from bibr.pipeline.context import (
    ConsolidationMode,
    MemoryMode,
    RefParseStrategy,
    RefSegStrategy,
    RunMode,
)
from bibr.utils.pages import parse_pages as _parse_pages

if TYPE_CHECKING:
    from bibr.config import GlobalSettings


@dataclass
class ResolvedRunConfig:
    """Pipeline configuration derived from parsed ``chew`` arguments.

    Built by :func:`resolve_run_config` — plain data, no I/O.
    """

    ocr_backend: str
    memory_mode: MemoryMode
    llm_backend: str
    ocr_url: str | None = None
    ocr_model: str | None = None
    ocr_profile: str | None = None
    device: str | None = None
    crossref: bool | None = None
    """Tri-state enrichment switch: ``True`` (``--crossref``), ``False``
    (``--no-crossref``), ``None`` follows ``CROSSREF_ENRICH`` (off by default)."""
    equations: bool = True
    no_llm: bool = False
    figure_images: bool | None = None
    include_regions: bool = False
    include_region_meta: bool = False
    include_diagnostics: bool = False
    start_page: int | None = None
    end_page: int | None = None
    consolidate: ConsolidationMode | None = None
    chunk_size: int = 1
    ref_seg: RefSegStrategy | None = None
    refs: RefParseStrategy | None = None
    ocr_summary_model: str | None = None
    mode: RunMode = "xl"
    """The run mode: ``standard`` makes no LLM call, ``xl`` uses the configured LLM
    (``--no-llm`` is an ``xl`` run that skips the LLM stages, see ``skips_llm``)."""
    ocr_summary_backend: str | None = None
    """The first concrete OCR candidate (``paddle`` expands to an ordered chain)."""
    ocr_requested: bool = True
    """Whether the user chose the OCR route (``--ocr``, ``--ocr-url``, ``OCR_BACKEND``, ...).
    A standard run that did not reads the PDF text layer."""
    ocr_text_layer_fallback: str | None = None
    """Why no automatic OCR runtime can start here, when
    ``OCR_FALLBACK_TO_TEXT_LAYER=auto`` swapped ``ocr_backend`` to
    ``text-layer`` (:func:`apply_text_layer_fallback`)."""

    @property
    def skips_llm(self) -> bool:
        """Whether the run makes no LLM call: standard mode, or ``--no-llm``."""
        return self.no_llm or self.mode == "standard"

    @property
    def uses_llm(self) -> bool:
        """Whether the run calls the configured LLM (an XL run without ``--no-llm``)."""
        return not self.skips_llm

    @property
    def mode_label(self) -> str:
        """Describe the effective combination, including an OCR fallback."""
        if self.no_llm:
            return "structure only (--no-llm)"
        if self.ocr_backend == "text-layer":
            return "standard + LLM" if self.uses_llm else "standard"
        return "bibr XL (OCR + LLM)" if self.uses_llm else "standard + OCR"

    @property
    def pipeline_ocr_backend(self) -> str:
        """The OCR backend the pipeline is built with.

        After the text-layer fallback the pipeline gets the automatic backend
        back: it finds the same blocker, switches to the text layer itself and
        marks each file it reads that way (``OCR_BACKEND_UNAVAILABLE``), as a
        library run on this machine does. An explicit ``--ocr text-layer``
        run carries no such warning.
        """
        return "paddle" if self.ocr_text_layer_fallback else self.ocr_backend

    def enrichment_enabled(self) -> bool:
        """Whether this run enriches references (mirrors ``RunConfig.enrichment_enabled``).

        ``--no-llm`` forces enrichment off, an explicit ``--crossref`` /
        ``--no-crossref`` wins next, and otherwise the ``CROSSREF_ENRICH``
        setting decides. ``refs=off`` leaves nothing to enrich — Crossref
        works on references — so it also reads as off.
        """
        if self.no_llm or self.refs == "off":
            return False
        if self.crossref is not None:
            return self.crossref
        from bibr.config import Settings

        return bool(Settings.crossref.enrich)

    def active_stages(self, files: Iterable[Path] | None = None) -> list[str]:
        """Progress stages for known input formats, or every format before discovery."""
        from bibr.pipeline.progress import STAGES, stages_for_files

        stages = list(STAGES) if files is None else stages_for_files(STAGES, files)
        if not self.enrichment_enabled():
            stages.remove("enrich")
        return stages

    def stage_labels(self) -> dict[str, str] | None:
        """Names of steps that differ from the usual ones in this run."""
        # No OCR model runs on the text-layer route; the step only reads the PDF.
        if self.ocr_backend == "text-layer":
            return {"ocr": "Reading the PDF text layer"}
        return None


def resolve_run_config(args) -> ResolvedRunConfig:
    """Derive the pipeline run configuration from parsed ``chew`` args.

    Reads (but never mutates) ``Settings`` for the OCR backend fallback;
    flag/preset overrides are applied separately by ``_apply_runtime_settings``.
    Raises ``ValueError`` describing the offending option (``--pages``,
    ``--ocr-model``/``--ocr-profile``).
    """
    from bibr.config import snapshot_settings
    from bibr.ocr.registry import (
        TEXT_LAYER_BACKEND,
        first_startable,
        resolve_backend_candidates,
    )
    from bibr.run_mode import resolve_ocr_request, resolve_run_mode

    settings = snapshot_settings()
    explicit = _explicit_mode(args)
    llm_flags = _llm_only_flags(args)
    mode = resolve_run_mode(
        settings,
        explicit=explicit,
        llm_backend=args.llm,
        llm_flags=llm_flags,
        no_llm=args.no_llm,
    )
    explicit_ocr_flag = (
        args.ocr is not None
        or bool(args.ocr_url)
        or bool(args.ocr_model)
        or getattr(args, "ocr_profile", None) is not None
    )
    ocr_backend, ocr_requested = resolve_ocr_request(
        settings,
        explicit=explicit,
        ocr=False if (explicit == "standard" and not explicit_ocr_flag) else args.ocr,
        llm_requested=bool(llm_flags),
        url=args.ocr_url,
        model=args.ocr_model,
        profile=getattr(args, "ocr_profile", None),
        no_llm=args.no_llm,
    )
    if ocr_backend != "paddle":
        ocr_backend = normalize_ocr_backend(ocr_backend)
    text_layer = ocr_backend == TEXT_LAYER_BACKEND
    ocr_url = None if text_layer else args.ocr_url
    ocr_model = None if text_layer else args.ocr_model
    ocr_profile = None if text_layer else getattr(args, "ocr_profile", None) or settings.ocr.profile
    llm_backend = _resolve_llm_backend(
        args.llm if isinstance(args.llm, str) else settings.llm.backend
    )
    if mode == "standard":
        # A standard run starts no LLM server and calls no provider, so it runs with
        # the cloud backend's memory, OCR-chain and streaming semantics.
        llm_backend = "cloud"
    # The LLM server the run starts: none under --no-llm or in a standard run.
    server_llm_backend = "cloud" if getattr(args, "no_llm", False) else llm_backend

    # Parse page range
    start_page, end_page = None, None
    if args.pages:
        start_page, end_page = _parse_pages(args.pages)

    if ocr_model and ocr_profile is None:
        model_name = ocr_model.lower()
        if "paddle" not in model_name and "glm" not in model_name:
            raise ValueError("Custom --ocr-model aliases require --ocr-profile {paddle,glm}.")

    # Determine memory mode: on a CUDA card it depends on whether a managed
    # local LLM server shares the card, and on whether the OCR route or bibr's
    # own models can load onto it at all.
    memory_mode = args.memory
    if memory_mode is None:
        from bibr.local.pipeline import _default_memory_mode

        memory_mode = _default_memory_mode(
            llm_backend=server_llm_backend, ocr_backend=ocr_backend, ocr_url=ocr_url
        )

    # Determine chunk size for batch processing
    from bibr.local.pipeline import _auto_batch_size

    chunk_size = args.batch_size if args.batch_size > 0 else _auto_batch_size(memory_mode)

    candidates = resolve_backend_candidates(ocr_backend, settings, llm_backend=server_llm_backend)
    summary_candidate = candidates[0]
    if len(candidates) > 1:
        summary_candidate = first_startable(candidates) or summary_candidate
    return ResolvedRunConfig(
        ocr_backend=ocr_backend,
        memory_mode=memory_mode,
        llm_backend=llm_backend,
        ocr_url=ocr_url,
        ocr_model=ocr_model,
        ocr_profile=ocr_profile,
        device=args.device,
        crossref=_resolve_crossref_flag(args),
        equations=not args.no_equations,
        no_llm=args.no_llm,
        figure_images=args.figure_images or None,
        include_regions=args.regions,
        include_region_meta=args.region_meta,
        include_diagnostics=getattr(args, "diagnostics", False),
        start_page=start_page,
        end_page=end_page,
        consolidate=args.consolidate,
        chunk_size=chunk_size,
        ref_seg=getattr(args, "ref_seg", None) or None,
        refs=getattr(args, "refs", None) or None,
        ocr_summary_model=summary_candidate.model,
        mode=mode,
        ocr_summary_backend=summary_candidate.backend,
        ocr_requested=ocr_requested,
    )


def _llm_only_flags(args) -> list[str]:
    """The per-run flags in ``args`` that can only run with an LLM, as typed."""
    from bibr.run_mode import LLM_PARSE_STRATEGIES

    flags: list[str] = []
    if getattr(args, "llm", None) is not None:
        flags.append("--llm" if args.llm is True else f"--llm {args.llm}")
    refs = getattr(args, "refs", None)
    if refs in LLM_PARSE_STRATEGIES:
        flags.append(f"--refs {refs}")
    if getattr(args, "ref_seg", None) == "llm":
        flags.append("--ref-seg llm")
    return flags


def _explicit_mode(args) -> str | None:
    if any(getattr(args, name, False) for name in ("standard", "lite", "fast")):
        return "standard"
    if getattr(args, "xl", False) or getattr(args, "full", False):
        return "xl"
    return None


def _resolve_crossref_flag(args) -> bool | None:
    """``--crossref`` → True, ``--no-crossref`` → False, neither → None (setting decides)."""
    if getattr(args, "crossref", False):
        return True
    if getattr(args, "no_crossref", False):
        return False
    return None


def _apply_runtime_settings(args) -> None:
    """Apply preset config + per-flag overrides to the global Settings.

    Mutates ``bibr.config.Settings`` in place. Called once at the start
    of ``_run_process`` before pipeline construction so the pipeline
    sees the final values.
    """
    from rich.console import Console
    from rich.markup import escape

    import bibr.config

    if args.preset:
        from bibr.presets import PresetManager

        # Mirror the same dir-resolution logic the ``preset`` subcommand uses
        # so ``BIBR_PRESETS_DIR`` is honored consistently across both call sites.
        presets_dir_str = os.environ.get("BIBR_PRESETS_DIR", "").strip()
        mgr = (
            PresetManager(presets_dir=Path(presets_dir_str)) if presets_dir_str else PresetManager()
        )
        try:
            unknown = mgr.apply_to_settings(args.preset, bibr.config.Settings)
            if unknown:
                Console(stderr=True).print(
                    f"[yellow]![/yellow] Preset [cyan]{args.preset}[/cyan] has "
                    f"{len(unknown)} unknown setting(s) (skipped): "
                    + escape(", ".join(sorted(unknown)))
                )
        except FileNotFoundError:
            console = Console(stderr=True)
            console.print(f"[red]✗[/red] Preset [cyan]{args.preset}[/cyan] not found.")
            names = mgr.list_presets()
            console.print("  Available: " + (", ".join(names) or "(none)"))
            sys.exit(1)

    if args.llm_provider:
        bibr.config.Settings.llm.provider = args.llm_provider
        bibr.config.Settings.llm.apply_provider_default_model()
    if args.llm_model:
        bibr.config.Settings.llm.model = args.llm_model
    if args.no_equations:
        bibr.config.Settings.EQUATION_EXTRACTION = False
    # --refs / --ref-seg are per-run options: they ride the pipeline's
    # RunConfig (see the LocalPipeline construction) instead of mutating
    # the process-global Settings.


def _resolve_llm_backend(raw: str) -> str:
    """Resolve the ``--llm`` value to a concrete backend.

    Thin wrapper over :func:`bibr.local.pipeline.resolve_llm_backend` — the
    library-level single source of truth, shared with ``LocalPipeline``.
    """
    from bibr.local.pipeline import resolve_llm_backend

    return resolve_llm_backend(raw)


def _preflight_local_backend(backend: str) -> str | None:
    """Return an error message if a managed local LLM backend can't run here.

    Fail fast before OCR: unsupported hardware (no NVIDIA GPU, not Apple
    Silicon) or a missing launcher would otherwise crash/hang deep in the run.
    Returns ``None`` when the backend is ready to launch; a slow llama.cpp
    build is logged as a warning, not refused.
    """
    problem = _local_llm_backend_blocker(backend)
    if problem is None and backend == "llama-cpp":
        from bibr.local.llama_cpp import (
            cuda_steering_hint,
            find_llama_server,
            install_hint,
            probe_backend_kind,
            probe_gpu_backend,
        )

        prefix = find_llama_server()
        if prefix is None:
            return None
        # Soft check only — CPU builds are usable but painfully slow; surface
        # that at doctor time rather than hard-failing preflight (users may be
        # smoke-testing install order before swapping in a CUDA binary).
        gpu = probe_gpu_backend(prefix)
        if gpu is False:
            import logging

            logging.getLogger(__name__).warning(
                "llama.cpp appears to be a CPU-only build; OCR/LLM will be very slow. %s",
                install_hint(),
            )
        else:
            # Not CPU-only: the Vulkan build runs but is slower than CUDA on
            # NVIDIA for bibr's prefill-heavy workload — nudge toward CUDA.
            steer = cuda_steering_hint(probe_backend_kind(prefix))
            if steer is not None:
                import logging

                logging.getLogger(__name__).warning("%s", steer)
    return problem


def _local_llm_backend_blocker(backend: str) -> str | None:
    """Why a managed local LLM backend cannot start here, or ``None``.

    The hard half of :func:`_preflight_local_backend`, without its llama.cpp
    speed warnings: ``bibr doctor`` reports those itself, and takes its
    pass/fail verdict from here so it refuses exactly what ``bibr chew`` refuses.
    """
    import importlib.util
    import shutil

    from bibr.local.llm_models import detect_hardware

    if backend == "llmster":
        if shutil.which("lms") is not None:
            return None
        return (
            "llmster backend selected but LM Studio's `lms` CLI is not installed. "
            "Install it manually with: curl -fsSL https://lmstudio.ai/install.sh | bash"
        )

    if backend == "llama-cpp":
        from bibr.local.llama_cpp import find_llama_server, install_hint

        if find_llama_server() is None:
            return (
                "llama.cpp backend selected but no server executable was found. " + install_hint()
            )
        return None

    platform_key, _ = detect_hardware()
    if platform_key is None:
        return (
            "--llm local needs an NVIDIA GPU (vLLM) or Apple Silicon "
            "(vllm-mlx); neither was detected. Use --llm cloud (hosted API) or run "
            "a local Ollama server (LLM_PROVIDER=ollama, LLM_BACKEND=cloud)."
        )
    if backend == "vllm" and (
        importlib.util.find_spec("vllm") is None and shutil.which("uv") is None
    ):
        return (
            "vllm backend selected but neither the 'vllm' package nor 'uv' is "
            "available. Install uv (https://astral.sh/uv) to run vLLM in an isolated environment."
        )
    if backend == "vllm-mlx":
        from bibr.local.vllm_mlx_runtime import vllm_mlx_unavailable_reason

        unavailable_reason = vllm_mlx_unavailable_reason()
        if unavailable_reason is not None:
            from bibr.utils.extras import install_hint as extra_hint

            return (
                "vllm-mlx backend selected but not installed or incomplete "
                f"({unavailable_reason}). Install with: {extra_hint('local-mlx')}."
            )
    if backend == "rapid-mlx":
        from bibr.local.rapid_mlx import rapid_mlx_install_command, rapid_mlx_unavailable_reason

        unavailable_reason = rapid_mlx_unavailable_reason()
        if unavailable_reason is not None:
            return (
                "rapid-mlx backend selected but the launcher is not available "
                f"({unavailable_reason}). Install with: {rapid_mlx_install_command()}."
            )
    return None


def _ocr_candidate_unavailable_reason(backend: str) -> str | None:
    """Cheap, start-nothing check that a managed local OCR runtime can launch.

    Returns ``None`` for backends this function does not vet (HTTP backends
    validate themselves at startup; a cloud vision backend is checked only for
    its provider SDK extra) and for runtimes whose launcher and hardware are
    present. The check itself is the library's
    (:func:`bibr.ocr.registry.local_runtime_unavailable_reason`), which the
    text-layer fallback also asks.
    """
    from bibr.ocr.registry import local_runtime_unavailable_reason

    return local_runtime_unavailable_reason(backend)


def _preflight_ocr_runtime(config: ResolvedRunConfig) -> str | None:
    """Fail fast when no local OCR runtime can start for the PDFs in this run.

    The transactional startup chain would reach the same verdict — but only
    after the layout model has loaded and, for ``paddle-vllm``, after a
    multi-GB vLLM bootstrap. Explicit ``--ocr-url`` runs and cloud/HTTP
    backends are not vetted here; their own startup paths report failures.
    """
    if config.ocr_url:
        return None
    from bibr.ocr.registry import TEXT_LAYER_BACKEND

    if config.ocr_backend == TEXT_LAYER_BACKEND:
        # Reads the PDF's own text layer: there is no runtime to start.
        return None
    if config.ocr_backend in _CLOUD_OCR_KEYS:
        return _cloud_ocr_key_problem(config.ocr_backend)
    return _ocr_runtime_blocker(config.ocr_backend, llm_backend=_run_llm_backend(config))


#: The setting(s) that hold the key each cloud vision OCR backend sends.
_CLOUD_OCR_KEYS = {
    "gemini": "GOOGLE_API_KEY (or LLM_API_KEY)",
    "openai": "LLM_API_KEY (or OPENAI_API_KEY)",
    "anthropic": "ANTHROPIC_API_KEY",
}


def _cloud_ocr_key_problem(backend: str) -> str | None:
    """Why the cloud vision OCR *backend* cannot be called, or ``None``.

    Without a key every region's request fails on its own, after the layout
    model has loaded, and the run ends in a wall of SDK retry errors. The key
    is looked up the way the OCR client looks it up; no client is built.
    """
    import os

    from bibr.config import Settings
    from bibr.local.ocr_cloud import _api_key_for_provider

    if _api_key_for_provider(backend, Settings):
        return None
    # The OpenAI SDK also reads OPENAI_API_KEY from the process environment.
    if backend == "openai" and os.environ.get("OPENAI_API_KEY"):
        return None
    return (
        f"The {backend} OCR backend sends page images to a cloud model and needs an API "
        f"key: set {_CLOUD_OCR_KEYS[backend]} in .env or the environment."
    )


def _front_tagger_bundle(model_id: str, revision: str | None) -> Path | None:
    """The tagger's ONNX bundle as the pipeline finds it; network failures are raised."""
    from bibr.utils.ml_runtime import find_onnx_bundle

    return find_onnx_bundle(model_id, revision, label="front-matter tagger", raise_transient=True)


def _preflight_model_overrides(
    config: ResolvedRunConfig, warn=None, *, load: bool = True
) -> str | None:
    """Fail fast when a model setting changed from its default cannot be loaded.

    An override (see :mod:`bibr.utils.model_overrides`) that does not load
    stops the run instead of falling back to the shipped model, so a bad
    setting would otherwise stop it at its first paper, or, for a model only
    some papers reach, part-way through. Every override this run loads (its
    mode, ``--no-llm``, ``--refs`` and ``--ref-seg``), a local path or a Hub
    id, is loaded here as the run loads it, probe included; with every model
    setting at its default nothing is. An override this run never asks is not
    loaded: ``warn`` receives one line for it, naming the setting and why. It
    also receives one for a setting that names the default of an earlier bibr.
    ``load=False`` (a plan) checks the settings and loads and fetches nothing.
    """
    from bibr.config import Settings, snapshot_settings
    from bibr.run_mode import run_settings
    from bibr.utils.model_overrides import check_model_overrides, outdated_models

    try:
        settings = run_settings(
            snapshot_settings(Settings),
            mode=getattr(config, "mode", "xl"),
            llm_backend=getattr(config, "llm_backend", "cloud"),
            no_llm=getattr(config, "no_llm", False) is True,
        )
        if config.refs:
            settings.REF_PARSE_STRATEGY = config.refs
        if config.ref_seg:
            settings.REF_SEG_STRATEGY = config.ref_seg
    except Exception as exc:  # noqa: BLE001 - the preflight reports, it never crashes
        return f"Model override problem: the run's settings could not be read ({exc})"
    problems, warnings = check_model_overrides(
        settings,
        load=load,
        memory_mode=getattr(config, "memory_mode", None),
        no_llm=getattr(config, "no_llm", False) is True,
    )
    if warn is not None:
        for env, value in outdated_models(settings):
            replaced = (
                "This version cannot use it and reads tables with its own. "
                if env.startswith("OCR_TABLE_SPECIALIST_")
                else ""
            )
            warn(
                f"{env}={value} is the model of an earlier bibr. {replaced}"
                "bibr doctor says where it is set."
            )
        for line in warnings:
            warn(f"Model override: {line}")
    if not problems:
        return None
    return "Model override problem: " + "; ".join(problems)


def _preflight_front_tagger(config: ResolvedRunConfig) -> str | None:
    """Fail fast when a standard run cannot load the front-matter tagger.

    A standard run takes the title, the authors and the abstract from the tagger
    alone. Without its bundle the pipeline goes on, exports every paper with
    those fields empty and a warning, and exits 0. The bundle is resolved the
    way the pipeline resolves it (a download on a first run, the cache after
    that), so a run that passes the check does not download it twice. A null
    ``ML_FRONT_TAGGER_MODEL_ID`` is a choice to run without the tagger and is
    not checked.
    """
    if getattr(config, "mode", "xl") != "standard" or config.no_llm:
        return None
    from bibr.config import Settings

    ml = Settings.ml
    model_id = ml.front_tagger_model_id
    if not model_id:
        return None
    revision = ml.front_tagger_revision or None
    name = f"{model_id}@{revision}" if revision else str(model_id)
    lead = (
        "Standard mode reads the title, the authors and the abstract with the front-matter "
        f"tagger, and its model ({name}) "
    )
    tail = " Without it every paper would be exported with those fields empty."
    try:
        bundle = _front_tagger_bundle(str(model_id), revision)
    except Exception as exc:  # noqa: BLE001 - raise_transient passes on network failures only
        detail = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
        return (
            f"{lead}could not be downloaded ({detail}).{tail} Check the network connection "
            "and run again; a bundle that is already downloaded is used offline."
        )
    if bundle is None:
        return (
            f"{lead}was not found.{tail} Check ML_FRONT_TAGGER_MODEL_ID (a Hub repo id or a "
            "local directory that holds an onnx/ bundle) and ML_FRONT_TAGGER_REVISION, or "
            "run with --xl to read the front matter with an LLM."
        )
    return None


def _run_llm_backend(config: ResolvedRunConfig) -> str:
    """The LLM backend whose server the run starts: ``cloud`` under ``--no-llm`` or standard."""
    # ``getattr``: the preflights also take any object shaped like the config.
    skips = config.no_llm or getattr(config, "mode", "xl") == "standard"
    return "cloud" if skips else config.llm_backend


def apply_text_layer_fallback(
    config: ResolvedRunConfig, preflight: Callable[[ResolvedRunConfig], str | None]
) -> tuple[ResolvedRunConfig, str | None]:
    """Swap an automatic OCR backend that cannot start for the text layer.

    Only with ``OCR_FALLBACK_TO_TEXT_LAYER=auto``, the automatic ``paddle``
    selector and no ``--ocr-url``. *preflight* is the caller's
    :func:`_preflight_ocr_runtime` (each command module holds its own
    reference). Returns the config to show and preflight, and, when it was
    swapped, the warning to print once; otherwise the config unchanged and
    None, and the caller's own preflight refuses the run as before. Build the
    pipeline with :attr:`ResolvedRunConfig.pipeline_ocr_backend`.
    """
    from bibr.config import Settings
    from bibr.ocr.registry import TEXT_LAYER_BACKEND, TEXT_LAYER_MODEL

    if (
        Settings.ocr.fallback_to_text_layer != "auto"
        or config.ocr_url
        or config.ocr_backend != "paddle"
    ):
        return config, None
    refusal = preflight(config)
    if refusal is None:
        return config, None
    # The refusal lists one "  - <backend>: <reason>" line per candidate and
    # then the alternatives, one of which is this setting: keep the reasons.
    blockers = [
        line.strip()[2:] for line in refusal.splitlines() if line.strip().startswith("- ")
    ] or [refusal.split("Alternatives:", 1)[0].strip()]
    swapped = replace(
        config,
        ocr_backend=TEXT_LAYER_BACKEND,
        ocr_model=None,
        ocr_profile=None,
        ocr_summary_model=TEXT_LAYER_MODEL,
        ocr_text_layer_fallback="; ".join(blockers),
    )
    listed = "\n".join(f"  - {blocker}" for blocker in blockers)
    warning = (
        "No OCR backend can start on this machine, so PDFs are read from their embedded "
        "text layer (OCR_FALLBACK_TO_TEXT_LAYER=auto). Born-digital PDFs work; scanned PDFs "
        f"fail, since they need OCR:\n{listed}"
    )
    return swapped, warning


def _ocr_runtime_blocker(ocr_backend: str, *, llm_backend: str | None = None) -> str | None:
    """Why no candidate of ``ocr_backend``'s startup chain can start here, or ``None``.

    Shared by the ``bibr chew``/``bibr batch`` preflight and ``bibr doctor``.
    ``llm_backend`` is the run's resolved LLM backend (see
    ``bibr.ocr.registry.automatic_backend_names``).
    """
    from bibr.config import Settings
    from bibr.ocr.registry import LOCAL_OCR_SETUP_URL, resolve_backend_candidates

    candidates = resolve_backend_candidates(ocr_backend, Settings, llm_backend=llm_backend)
    blockers: list[str] = []
    for candidate in candidates:
        reason = _ocr_candidate_unavailable_reason(candidate.backend)
        if reason is None:
            return None
        blockers.append(f"{candidate.backend}: {reason}")
    if not blockers:
        return None
    alternatives = (
        "Alternatives: point --ocr-url at an external OCR server, use a cloud vision "
        "backend (--ocr gemini|openai|anthropic), or read born-digital PDFs from their "
        "text layer without OCR (--ocr text-layer, or OCR_FALLBACK_TO_TEXT_LAYER=auto)."
    )
    steps = f"Setup, step by step: {LOCAL_OCR_SETUP_URL}"
    if len(blockers) == 1 and ocr_backend != "paddle":
        return f"OCR backend cannot start here — {blockers[0]}.\n{steps}\n{alternatives}"
    listed = "\n".join(f"  - {blocker}" for blocker in blockers)
    return (
        f"No local OCR runtime can start on this machine for PDF input:\n{listed}\n"
        f"{steps}\n{alternatives}"
    )


def _preflight_opencv() -> tuple[str, str] | None:
    """``(problem, repair command)`` when PDF input needs opencv and it is unusable.

    opencv is only on the torch layout path (transformers' image processor
    imports cv2); a core install runs layout through ONNX Runtime, where the
    crop and post-processing are Pillow/numpy, so a missing cv2 is not a
    reason to refuse the PDF. ``bibr chew`` and ``bibr batch`` both ask here,
    so they refuse the same runs with the same repair.
    """
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return None
    # Looked up through the package root at call time so that
    # ``monkeypatch.setattr("bibr.local.cli._opencv_unavailable_reason", ...)``
    # (used by existing tests) takes effect.
    from bibr.local.cli import _opencv_unavailable_reason

    reason = _opencv_unavailable_reason()
    if reason is None:
        return None
    from bibr.utils.extras import uv_tool_hint

    repair = (
        uv_tool_hint("torch") or "uv sync --extra torch"
        if "not installed" in reason
        else "uv pip install --reinstall opencv-python-headless"
    )
    return f"Layout/OCR image runtime unavailable: {reason}", repair


def _managed_llm_model(backend: str, settings: "GlobalSettings") -> str:
    """The model a managed backend will serve — mirrors each server's own resolution."""
    if backend == "llmster":
        return settings.llm.llmster_model or settings.llm.llmster_model_id
    if settings.llm.local_model:
        return settings.llm.local_model
    if backend == "rapid-mlx":
        return settings.llm.rapid_mlx_model
    from bibr.local.llm_models import default_local_model

    return default_local_model(backend)


def _managed_llm_weight_repo(backend: str, settings: "GlobalSettings") -> str | None:
    if backend == "llmster":
        return None
    return _managed_llm_model(backend, settings)

"""``--dry-run``: resolve and print the plan without processing anything.

Every helper below only reads already-resolved ``ResolvedRunConfig`` fields
or ``Settings`` values (or performs cheap platform/RAM probes identical to
ones the real run already does via ``resolve_run_config``/``_default_memory_mode``)
— none of them construct a pipeline, backend client, or HTTP/HF-hub session.
"""

import contextlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape

from bibr.local.cli import ui
from bibr.local.cli.inputs import _resolve_single_output_path
from bibr.local.cli.run_config import (
    ResolvedRunConfig,
    _managed_llm_model,
    _managed_llm_weight_repo,
    _preflight_local_backend,
    _preflight_ocr_runtime,
    _preflight_opencv,
    _run_llm_backend,
)
from bibr.ocr.profiles import GLM_SERVED_MODEL_ALIAS

if TYPE_CHECKING:
    from huggingface_hub import CachedRepoInfo

# Mirrors what ``resolve_served_model`` resolves for each HTTP backend, so the
# preview cannot drift from what the run actually asks the server for.
_OCR_HTTP_DEFAULT_SERVED_NAME = {
    "glm-http": GLM_SERVED_MODEL_ALIAS,
    "paddle-http": "paddle-ocr-vl-1.8",
    "serve-http": GLM_SERVED_MODEL_ALIAS,
}

# Field on ``Settings.ocr`` each local in-process OCR engine falls back to
# when no explicit ``--ocr-model`` is given — mirrors the ``model_path or
# Settings.ocr.<field>`` line in that backend class's own ``__init__``
# (bibr/local/ocr.py). Backends not listed here
# either have no local weights (HTTP/vision) or are handled separately.
_OCR_LOCAL_WEIGHT_FIELD = {
    "paddle-vllm": "paddle_model",
    "paddle-sglang": "paddle_model",
    "paddle-rapid-mlx": "paddle_rapid_mlx_model",
    "paddle-mlx-vlm": "paddle_mlx_model",
    "glm-rapid-mlx": "rapid_mlx_model",
    "glm-llama": "llama_cpp_model",
}

# Best-effort approximate download sizes for the dry-run preview. Not exact —
# just enough to warn a user before a multi-GB pull. Grounded where possible
# in in-repo documentation (cited below); entries left out still say "will
# download" (a download is happening either way) but with "(size unknown)"
# rather than guessing a figure.
_APPROX_MODEL_SIZES: dict[str, str] = {
    # model_optimized.onnx of the pinned SaT 6-layer models, plus the XLM-R tokenizer.
    "scienceverse/bibr-sat-6l-sm-v31": "0.45 GB",
    "segment-any-text/sat-6l-sm": "0.45 GB",
    # ONNX layout detector (onnx/model.onnx).
    "scienceverse/bibr-layout-onnx": "0.13 GB",
    # Pix2Text MFR 1.5 ONNX display-formula specialist (encoder + merged KV-cache decoder).
    "strangelab/pix2text-mfr-1.5-onnx-cache": "120 MB",
    # AE3-TL page model, FP32 ONNX table-structure specialist.
    "scienceverse/bibr-ae3-tl": "124 MB",
    # MiniLM two-head section classifier, ~22M params (legacy v5).
    "scienceverse/bibr-section-classifier": "90 MB",
    # jhu-clsp/mmBERT two-head multilingual section classifiers (v6/v7 ONNX).
    "scienceverse/bibr-section-classifier-v6-mmbert-small": "0.57 GB",
    "scienceverse/bibr-section-classifier-v6-mmbert-base": "0.64 GB",
    "scienceverse/bibr-section-classifier-v7-mmbert-small": "0.27 GB",
    # jhu-clsp/mmBERT-small hierarchical multitask paper classifier (onnx/model.onnx, ~272 MB).
    "scienceverse/bibr-paper-classifier": "0.3 GB",
    # Frozen GBM bundle (bibr-gbm/1: JSON manifest + .npz trees), a few MB.
    "scienceverse/bibr-front-role-v1": "6 MB",
    "scienceverse/bibr-front-role-v2": "8 MB",
    # Front-matter tagger: encoder + CRF as one ONNX file (standard mode's title,
    # author and abstract reader).
    "scienceverse/bibr-front-tagger": "0.3 GB",
    "scienceverse/bibr-front-tagger-v2": "0.55 GB",
    # Frozen GBM bundle (bibr-gbm/1) — tabular model, negligible size.
    "scienceverse/bibr-geom-segmenter-v1": "1 MB",
    # Line-sequence tagger the geometry tier asks first (onnx/tagger.onnx).
    "scienceverse/bibr-ref-line-tagger-v1": "3 MB",
    "scienceverse/bibr-ref-line-tagger-v2": "3 MB",
    # answerdotai/ModernBERT-base (~150M params) encoder + CRF head.
    "scienceverse/bibr-segmenter-v1": "300 MB",
    # jhu-clsp/mmBERT-small token tagger in the CRF segmenter's place (onnx/model.onnx).
    "scienceverse/bibr-ref-text-segmenter-v1": "0.3 GB",
    "scienceverse/bibr-ref-text-segmenter-v2": "0.3 GB",
    # jhu-clsp/mmBERT-small encoder + CRF head as one ONNX file (onnx/model.onnx).
    "scienceverse/bibr-parser-v7-mmbert-small": "0.3 GB",
    "scienceverse/bibr-parser-v8-mmbert-small": "0.3 GB",
    # Statement tagger: ONNX paragraph classifier (v1 MiniLM 90 MB; v2 mmBERT-small INT8 150 MB).
    "scienceverse/bibr-statement-tagger-v1": "90 MB",
    "scienceverse/bibr-statement-tagger-v2": "0.15 GB",
    # GLM-OCR weight repos — same figures as _OCR_BACKEND_DOWNLOAD_NOTES in
    # bibr/setup_wizard.py (bf16 ~2.7 GB, llama.cpp Q8_0 GGUF quant smaller).
    # Bare repo id — the ":Q8_0" quant suffix is stripped before lookup (see
    # _hf_cache_status's ``bare_repo_id``).
    "THUDM/GLM-OCR": "2.7 GB",
    "PaddlePaddle/PaddleOCR-VL-1.6": "1.8 GB",
    "PaddlePaddle/PaddleOCR-VL-1.8": "1.8 GB",
    "olragon/PaddleOCR-VL-1.6-8bit": "1.0 GB",
    "mlx-community/PaddleOCR-VL-1.8-8bit": "1.0 GB",
    "mlx-community/GLM-OCR-bf16": "2.7 GB",
    "mlx-community/GLM-OCR-8bit": "1.4 GB",
    "ggml-org/GLM-OCR-GGUF": "1-2 GB",
    "mlx-community/Qwen3.5-4B-MLX-4bit": "2-3 GB",
    "qwen3.5-4b-4bit": "2-3 GB",
}

_HF_CACHE_REPO_ALIASES: dict[str, str] = {
    "qwen3.5-4b-4bit": "mlx-community/Qwen3.5-4B-MLX-4bit",
}

_GEOM_SEGMENTER_LABEL = "ref segmenter (geom)"
_GEOM_TAGGER_LABEL = "ref tagger (geom)"
_TEXT_SEGMENTER_LABEL = "ref segmenter (text, fallback)"
FORMULA_SPECIALIST_LABEL = "formula specialist (Pix2Text MFR 1.5)"
TABLE_SPECIALIST_LABEL = "table specialist (AE3-TL)"


_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")
_WEIGHT_SUFFIXES = (".onnx", ".npz", ".safetensors", ".gguf", ".bin", ".pt", ".joblib")


def _dry_run_ocr_model(config: ResolvedRunConfig) -> tuple[str, str | None]:
    """Return ``(model label to display, repo id to HF-cache-check or None)``.

    The repo id is ``None`` for backends that manage their own weights
    remotely (HTTP servers, cloud vision providers) — nothing local to check.
    """
    from bibr.config import Settings
    from bibr.ocr.registry import resolve_backend_candidates

    backend = config.ocr_backend
    if backend == "paddle":
        candidate = resolve_backend_candidates(
            backend, Settings, llm_backend=_run_llm_backend(config)
        )[0]
        # Served identity vs weight repo: the first candidate's display model
        # may be a server alias (paddle-vllm advertises
        # ``Settings.ocr.paddle_served_model``), while the HF cache holds the
        # repo its launcher loads (``Settings.ocr.paddle_model``). Map through
        # the same per-backend weight field the explicit-backend path uses so
        # the cache check cannot miss on the alias.
        weight_field = _OCR_LOCAL_WEIGHT_FIELD.get(candidate.backend)
        weight_repo = (
            config.ocr_model or getattr(Settings.ocr, weight_field)
            if weight_field is not None
            else candidate.model
        )
        return candidate.model, weight_repo
    if backend == "paddle-http":
        return config.ocr_model or Settings.ocr.paddle_served_model, None
    if backend in _OCR_HTTP_DEFAULT_SERVED_NAME:
        from bibr.config import snapshot_settings
        from bibr.ocr.profiles import resolve_served_model

        snapshot = snapshot_settings()
        served = config.ocr_model or resolve_served_model(
            requested_backend=backend,
            concrete_backend=backend,
            settings=snapshot,
            explicit_profile=config.ocr_profile or snapshot.ocr.profile,
        )
        return served, None
    if backend in ("gemini", "openai", "anthropic"):
        from bibr.config import snapshot_settings
        from bibr.ocr.profiles import cloud_vision_model

        return config.ocr_model or cloud_vision_model(backend, snapshot_settings()), None
    if backend == "text-layer":
        from bibr.ocr.registry import TEXT_LAYER_MODEL

        # No weights: the PDF's own text layer is read.
        return TEXT_LAYER_MODEL, None
    field = _OCR_LOCAL_WEIGHT_FIELD.get(backend)
    if field is None:
        return config.ocr_model or "(unknown)", None
    repo = config.ocr_model or getattr(Settings.ocr, field)
    return repo, repo


def _dry_run_ocr_candidates(config: ResolvedRunConfig):
    """Return the ordered runtime identities without importing or starting one."""
    from bibr.config import Settings
    from bibr.ocr.registry import resolve_backend_candidates

    return resolve_backend_candidates(
        config.ocr_backend, Settings, llm_backend=_run_llm_backend(config)
    )


def _dry_run_ocr_lines(config: ResolvedRunConfig) -> list[str]:
    """Which OCR runs where: one line, and one more for each runtime that ``--ocr local`` tries."""

    def identity(backend: str, model: str, profile: str | None) -> str:
        return f" {ui.SEP} ".join([backend, model, *([f"profile {profile}"] if profile else [])])

    candidates = _dry_run_ocr_candidates(config)
    device = _dry_run_device_label(config)
    if config.ocr_backend != "paddle":
        model = _dry_run_ocr_model(config)[0]
        profile = config.ocr_profile or candidates[0].profile
        return [f"{identity(config.ocr_backend, model, profile)} {ui.SEP} {device}"]
    return [
        f"local (the first of these that starts) {ui.SEP} {device}",
        *(
            f"{index}. {identity(each.backend, each.model, config.ocr_profile or each.profile)}"
            for index, each in enumerate(candidates, start=1)
        ),
    ]


def _dry_run_device_label(config: ResolvedRunConfig) -> str:
    """Device the real run would select — same probe ``bibr doctor`` reports."""
    if config.device:
        return config.device
    try:
        from bibr.utils.device import detect_torch_device

        return detect_torch_device()
    except ImportError:
        # Core install: the local models run on ONNX Runtime.
        from bibr.utils.onnx_providers import get_ort_providers, selected_device

        return f"{selected_device(get_ort_providers(model_name='dry-run'))} (onnxruntime)"


def _dry_run_llm_label(config: ResolvedRunConfig) -> str:
    """LLM provider/model the real run would use, or the disabled marker."""
    if config.no_llm:
        return "disabled (--no-llm)"
    if config.mode == "standard":
        return "disabled (standard mode)"
    from bibr.config import Settings
    from bibr.local.pipeline import LOCAL_LLM_BACKENDS

    if config.llm_backend in LOCAL_LLM_BACKENDS:
        model = _managed_llm_model(config.llm_backend, Settings)
        return f"{config.llm_backend} (managed local server, model={model})"
    return f"{Settings.llm.provider}/{Settings.llm.model}"


def _dry_run_mode_label(config: ResolvedRunConfig) -> str:
    """The run mode and what it runs, as the real run's mode line puts it."""
    if config.no_llm:
        return f"{config.mode_label}: skips authors, references, equations and Crossref"
    if config.uses_llm:
        return f"{config.mode_label}: checks uncertain fields with the configured LLM"
    if config.ocr_backend != "text-layer":
        return f"{config.mode_label}: local metadata extraction, no LLM checks"
    return "standard: local models only, no LLM calls (add --ocr, --llm or both with --xl)"


def _dry_run_ref_strategies(config: ResolvedRunConfig) -> tuple[str, str]:
    """``(segmentation, parse)`` the run uses, with the LLM ones swapped out in a standard run."""
    from bibr.run_mode import resolve_ref_strategies, standard_settings

    standard = config.mode == "standard" and not config.no_llm
    settings = standard_settings() if standard else None
    return resolve_ref_strategies(
        config.ref_seg, config.refs, settings=settings, llm_skipped=standard
    )


def _dry_run_memory_mode_label(args, config: ResolvedRunConfig) -> str:
    """Resolved memory mode plus how it was decided (mirrors ``_default_memory_mode``)."""
    if args.memory is not None:
        return f"{config.memory_mode} (explicit --memory)"
    from bibr.config import Settings

    if Settings.pipeline.memory_mode:
        return f"{config.memory_mode} (PIPELINE_MEMORY_MODE setting)"
    return f"{config.memory_mode} (auto-detected from system RAM, CUDA VRAM and the LLM backend)"


def _dry_run_enrichment_lines(config: ResolvedRunConfig, parse_strategy: str) -> list[str]:
    """Crossref on/off (with the reason), resolver state, and consolidate mode.

    Mirrors ``ResolvedRunConfig.enrichment_enabled`` / ``RunConfig.enrichment_enabled``:
    ``no_llm`` forces ``crossref=False`` inside ``LocalPipeline.__init__``
    (never mind ``--crossref``'s own value) — checked first so the displayed
    reason matches what actually turned it off; then the explicit flag, then
    ``refs=off`` (nothing to enrich), then the ``CROSSREF_ENRICH`` setting,
    which is off unless the deployment opted in.
    """
    from bibr.config import Settings

    lines = []
    setting_explicit = "enrich" in Settings.crossref.model_fields_set
    crossref_on = (
        not config.no_llm
        and parse_strategy != "off"
        and (config.crossref if config.crossref is not None else bool(Settings.crossref.enrich))
    )
    if not crossref_on:
        if config.no_llm:
            reason = "--no-llm"
        elif config.crossref is False:
            reason = "--no-crossref"
        elif parse_strategy == "off":
            reason = "refs=off"
        elif setting_explicit:
            reason = "CROSSREF_ENRICH=false"
        else:
            reason = "off by default; enable with --crossref or CROSSREF_ENRICH=true"
        lines.append(f"Crossref: disabled ({reason})")
        return lines
    lines.append(
        "Crossref: enabled (--crossref)"
        if config.crossref is True
        else "Crossref: enabled (CROSSREF_ENRICH=true)"
    )
    if Settings.resolver.url and Settings.resolver.enrich:
        lines.append(f"  resolver: {Settings.resolver.url}")
    else:
        lines.append("  resolver: disabled")
    consolidate_mode = config.consolidate or Settings.crossref.consolidate
    lines.append(f"  consolidate: {consolidate_mode}")
    return lines


def display_wtpsplit_repo_id(value: str) -> str:
    """Return the runtime-resolved wtpsplit source for dry-run output."""
    from bibr.segmenter_base import resolve_wtpsplit_model

    resolved = resolve_wtpsplit_model(value)
    if resolved.is_local:
        return f"local bundle: {resolved.model_name}"
    if resolved.hub_prefix is None:
        return resolved.model_name
    return f"{resolved.hub_prefix}/{resolved.model_name}"


def _pinned_commit(repo_id: str) -> str | None:
    """The commit the run loads *repo_id* at, or None when its setting names a branch or no pin."""
    from bibr.config import Settings
    from bibr.segmenter_base import resolve_wtpsplit_model
    from bibr.utils.model_overrides import MODEL_SETTINGS, setting_value, table_model

    layout, ocr = Settings.layout, Settings.ocr
    pins = [setting_value(Settings, spec.env) for spec in MODEL_SETTINGS]
    pins += [
        (layout.onnx_model_id, layout.onnx_revision),
        (layout.model_id, layout.model_revision),
        (ocr.formula_specialist_model_id, ocr.formula_specialist_revision),
        table_model(Settings),
        (ocr.paddle_model, ocr.paddle_revision),
    ]
    if repo_id == display_wtpsplit_repo_id(Settings.WTPSPLIT_MODEL):
        sentences = resolve_wtpsplit_model(
            Settings.WTPSPLIT_MODEL, Settings.WTPSPLIT_MODEL_REVISION
        )
        pins.append((repo_id, sentences.revision))
    revision = next((commit for value, commit in pins if value == repo_id), None)
    return revision if revision and _COMMIT_HASH.fullmatch(revision) else None


def _matching_revisions(repo: "CachedRepoInfo", commit: str | None) -> list:
    """Revisions in *repo* matching *commit* (or all revisions if unpinned) that hold weights."""
    return [
        cached
        for cached in repo.revisions
        if (commit is None or cached.commit_hash == commit)
        and any(file.file_name.endswith(_WEIGHT_SUFFIXES) for file in cached.files)
    ]


def _holds_commit(repo: "CachedRepoInfo", commit: str | None) -> bool:
    """Whether the cached *repo* has model weights at *commit*."""
    return bool(_matching_revisions(repo, commit))


_RAPID_MLX_OCR_BACKENDS = frozenset({"paddle-rapid-mlx", "glm-rapid-mlx"})


def _resolved_ocr_backend(config: ResolvedRunConfig) -> str:
    """Resolve the concrete primary OCR backend for *config* (e.g. auto ``paddle``)."""
    backend = config.ocr_backend
    if backend != "paddle":
        return backend
    from bibr.config import Settings
    from bibr.ocr.registry import resolve_backend_candidates

    candidates = resolve_backend_candidates(backend, Settings, llm_backend=_run_llm_backend(config))
    return candidates[0].backend if candidates else backend


def _configured_cache_dir(
    repo_id: str,
    *,
    llm_backend: str | None = None,
    ocr_backend: str | None = None,
) -> str | None:
    """The custom Rapid-MLX HF cache dir when *repo_id* is actually read by Rapid-MLX, else None."""
    from bibr.config import Settings
    from bibr.local.llm_models import REGISTRY

    rapid_cache: str | None = None
    if Settings.rapid_mlx.hf_hub_cache:
        rapid_cache = Settings.rapid_mlx.hf_hub_cache
    elif Settings.rapid_mlx.hf_home:
        rapid_cache = str(Path(Settings.rapid_mlx.hf_home) / "hub")
    if rapid_cache is None:
        return None
    # Rapid-MLX OCR backends (paddle-rapid-mlx, glm-rapid-mlx, or auto paddle
    # resolved to Rapid-MLX first) always read Rapid-MLX's cache override,
    # including custom --ocr-model and independently changed paddle_rapid_mlx_model.
    if ocr_backend in _RAPID_MLX_OCR_BACKENDS:
        return rapid_cache
    # Rapid-MLX LLM models (pinned MLX builds, aliases like qwen3.5-4b-4bit,
    # custom or unpinned MLX repos) read Rapid-MLX's cache override; never
    # hijack GGUF (:QUANT) or non-MLX registry variants (vLLM/llama.cpp).
    if llm_backend == "rapid-mlx":
        aliased = _HF_CACHE_REPO_ALIASES.get(repo_id, repo_id)
        if ":" in aliased:
            return None
        variant = next((v for m in REGISTRY for v in m.variants if v.hf_id == repo_id), None)
        if variant is not None and variant.platform != "mlx":
            return None
        return rapid_cache
    return None


def _resolve_repo_snapshot(
    repo_id: str,
    *,
    llm_backend: str | None = None,
    ocr_backend: str | None = None,
) -> tuple[Path, str, Path | None, str | None]:
    """Return ``(cache_root, bare_repo, snapshot_dir, quant)`` for the exact revision bibr reads."""
    from bibr.local.llm_models import REGISTRY, variant_revision

    aliased = _HF_CACHE_REPO_ALIASES.get(repo_id, repo_id)
    bare_repo, has_quant, quant = aliased.partition(":")
    cache_dir = _configured_cache_dir(repo_id, llm_backend=llm_backend, ocr_backend=ocr_backend)
    root = hf_cache_root(cache_dir)
    repo_dir = root / f"models--{bare_repo.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return root, bare_repo, None, quant if has_quant else None
    variant = next((v for m in REGISTRY for v in m.variants if v.hf_id == repo_id), None)
    pinned = variant_revision(variant) if variant is not None else _pinned_commit(bare_repo)
    snap: Path | None = None
    if pinned is not None:
        candidate = snapshots_dir / pinned
        if candidate.is_dir():
            snap = candidate
    else:
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            try:
                commit = ref_main.read_text(encoding="utf-8").strip()
                candidate = snapshots_dir / commit
                if commit and candidate.is_dir():
                    snap = candidate
            except OSError:
                pass
    return root, bare_repo, snap, quant if has_quant else None


def _validate_gguf_repo_status(
    repo_id: str, cache_dir: str | None, *, require_projector: bool
) -> str | None:
    """Validate a ``repo:QUANT`` GGUF model in the HF cache matching ``hub_pins.cached_gguf``."""
    from bibr.utils.hf_cache import validate_cached_file

    bare_repo, _, quant = repo_id.partition(":")
    root = hf_cache_root(cache_dir)
    repo_dir = root / f"models--{bare_repo.replace('/', '--')}"
    ref_main = repo_dir / "refs" / "main"
    if not ref_main.is_file():
        return None
    try:
        commit = ref_main.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    snapshot = repo_dir / "snapshots" / commit
    if not commit or not snapshot.is_dir():
        return None
    entries = [p for p in snapshot.rglob("*.gguf") if p.is_file() or p.is_symlink()]
    projectors = [p for p in entries if "mmproj" in p.name.lower()]
    models = [p for p in entries if p not in projectors and quant.lower() in p.name.lower()]
    # Match hub_pins.cached_gguf: unambiguous single non-split model and (when needed) 1 projector.
    if len(models) != 1 or "-of-" in models[0].name:
        return None
    if require_projector and len(projectors) != 1:
        return None
    to_check = [models[0], *(projectors if require_projector else ())]
    for path in to_check:
        if problem := validate_cached_file(path):
            return f"damaged ({path.name}: {problem})"
    return "cached"


def _validate_repo_cache_on_disk(
    repo_id: str, commit: str | None, cache_dir: str | None
) -> str | None:
    """Return ``'damaged (...)'`` if the cached snapshot for *repo_id* has corrupt files."""
    from bibr.utils.hf_cache import validate_cached_snapshot

    root = hf_cache_root(cache_dir)
    repo_dir = root / f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    snap: Path | None = None
    if commit is not None:
        candidate = snapshots_dir / commit
        if not candidate.is_dir():
            return None
        snap = candidate
    else:
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            try:
                ref_commit = ref_main.read_text(encoding="utf-8").strip()
                candidate = snapshots_dir / ref_commit
                if ref_commit and candidate.is_dir():
                    snap = candidate
            except OSError:
                pass
    if snap is None:
        return None
    problem, damaged = validate_cached_snapshot(snap)
    if damaged or (problem is not None and problem != "no model weight files in snapshot"):
        return f"damaged ({problem})"
    return None


def _validate_local_bundle(bundle_str: str) -> str:
    """Check that a local bundle path exists and holds valid, non-empty model weights."""
    import os

    from bibr.utils.hf_cache import (
        _WEIGHT_FILE_SUFFIXES,
        validate_cached_file,
        validate_cached_snapshot,
    )

    bundle_path = Path(bundle_str).expanduser()
    if not bundle_path.exists():
        return "damaged (local bundle not found)"
    if bundle_path.is_file():
        if problem := validate_cached_file(bundle_path):
            return f"damaged ({bundle_path.name}: {problem})"
        return "available locally"
    # Validate standard snapshot layout first (including model.safetensors.index.json).
    problem, _damaged = validate_cached_snapshot(bundle_path)
    if problem is None:
        return "available locally"
    if problem != "no model weight files in snapshot":
        return f"damaged ({problem})"
    # User-owned local bundles may keep weights inside a linked sub-folder;
    # Path.rglob() does not traverse symlinked directories, so follow them here.
    weight_count = 0
    seen_dirs: set[tuple[int, int]] = set()
    try:
        for dirpath, dirnames, filenames in os.walk(bundle_path, followlinks=True):
            st = os.stat(dirpath)
            key = (st.st_dev, st.st_ino)
            if key in seen_dirs:
                dirnames[:] = []
                continue
            seen_dirs.add(key)
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                suffix = fpath.suffix.lower()
                if suffix in _WEIGHT_FILE_SUFFIXES:
                    weight_count += 1
                if (suffix in _WEIGHT_FILE_SUFFIXES or suffix == ".json") and (
                    err := validate_cached_file(fpath)
                ):
                    return f"damaged ({fpath.name}: {err})"
    except OSError as exc:
        return f"damaged (local bundle unreadable: {exc.strerror or type(exc).__name__})"
    if weight_count == 0:
        return f"damaged ({problem})"
    return "available locally"


def _hf_cache_status(
    repo_id: str,
    *,
    llm_backend: str | None = None,
    ocr_backend: str | None = None,
) -> str:
    """'cached' / 'damaged (...)' / 'will download (~size)' / 'will download (size unknown)' / unknown.

    Reads the local Hugging Face cache index (``scan_cache_dir`` — no
    network) when ``huggingface_hub`` is importable and validates cached
    model files structurally so truncated or corrupt weights are never
    reported as ready. A model pinned to a commit counts as cached at that
    commit only. *llm_backend* / *ocr_backend* scope custom Rapid-MLX cache
    overrides strictly to Rapid-MLX models.
    """
    if repo_id.startswith("local bundle: "):
        return _validate_local_bundle(repo_id.removeprefix("local bundle: ").strip())
    aliased = _HF_CACHE_REPO_ALIASES.get(repo_id, repo_id)
    bare_repo_id, has_quant, _quant = aliased.partition(":")
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return "cache state unknown (ml extra not installed)"
    from bibr.config import Settings

    cache_dir = _configured_cache_dir(repo_id, llm_backend=llm_backend, ocr_backend=ocr_backend)
    pinned = _pinned_build_cache_status(repo_id, cache_dir)
    if pinned is not None:
        return pinned
    if has_quant:
        require_projector = repo_id == Settings.ocr.llama_cpp_model
        gguf_status = _validate_gguf_repo_status(
            aliased, cache_dir, require_projector=require_projector
        )
        if gguf_status is not None:
            return gguf_status
        size = _APPROX_MODEL_SIZES.get(bare_repo_id)
        return f"will download (~{size})" if size else "will download (size unknown)"
    commit = _pinned_commit(bare_repo_id)
    # When an unpinned repo has refs/main pointing at a known commit, require
    # that active commit rather than substituting an older revision's weights.
    effective_commit = commit
    if effective_commit is None:
        ref_main = (
            hf_cache_root(cache_dir)
            / f"models--{bare_repo_id.replace('/', '--')}"
            / "refs"
            / "main"
        )
        if ref_main.is_file():
            with contextlib.suppress(OSError):
                effective_commit = ref_main.read_text(encoding="utf-8").strip() or None
    try:
        cache_info = scan_cache_dir(cache_dir=cache_dir) if cache_dir else scan_cache_dir()
        matched_repos = [
            repo
            for repo in cache_info.repos
            if repo.repo_id == bare_repo_id and _holds_commit(repo, effective_commit)
        ]
    except Exception:  # noqa: BLE001 — a broken/unreadable cache dir shouldn't crash the preview
        if damaged := _validate_repo_cache_on_disk(bare_repo_id, effective_commit, cache_dir):
            return damaged
        if hf_cache_root(cache_dir).exists():
            return "cache state unknown (could not scan HF cache)"
        # A fresh machine has no Hugging Face cache yet (``scan_cache_dir``
        # raises for a missing directory): nothing is cached, so every model is
        # a download, which is the answer the preview exists to give.
        matched_repos = []
    if matched_repos:
        # Validate real cached files on disk when present (unit tests that mock
        # scan_cache_dir with SimpleNamespace omit file_path).
        from bibr.utils.hf_cache import validate_cached_file, validate_cached_snapshot

        for repo in matched_repos:
            revs = _matching_revisions(repo, effective_commit)
            for rev in revs:
                real_paths = [
                    Path(fp) for f in rev.files if (fp := getattr(f, "file_path", None)) is not None
                ]
                if not real_paths:
                    return "cached"
                snap_dir = getattr(rev, "snapshot_path", None)
                if snap_dir is not None and Path(snap_dir).is_dir():
                    problem, _files = validate_cached_snapshot(Path(snap_dir))
                    if problem is not None:
                        return f"damaged ({problem})"
                    return "cached"
                for path in real_paths:
                    if (
                        path.suffix.lower() in _WEIGHT_SUFFIXES or path.suffix.lower() == ".json"
                    ) and (problem := validate_cached_file(path)):
                        return f"damaged ({path.name}: {problem})"
                return "cached"
    if damaged := _validate_repo_cache_on_disk(bare_repo_id, effective_commit, cache_dir):
        return damaged
    size = _APPROX_MODEL_SIZES.get(bare_repo_id)
    return f"will download (~{size})" if size else "will download (size unknown)"


def hf_cache_root(cache_dir: str | None) -> Path:
    """The Hugging Face hub cache directory a status check reads."""
    if cache_dir:
        return Path(cache_dir)
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def _pinned_build_cache_status(repo_id: str, cache_dir: str | None) -> str | None:
    """Cache status of a registry build pinned to a Hub commit, or None for any other id.

    Another revision of the same repository (such as its ``main``) does not
    count: the run downloads the pinned one. llama.cpp and MLX builds name
    their files (``hub_files``); a vLLM build counts as cached when the pinned
    commit's snapshot holds valid safetensors weights. *cache_dir* (Rapid-MLX's,
    on a Rapid-MLX run) is read for MLX builds only; vLLM, vllm-mlx and bibr's
    llama.cpp download use the default Hugging Face cache.
    """
    from bibr.local import hub_pins
    from bibr.local.llm_models import REGISTRY, variant_revision
    from bibr.utils.hf_cache import validate_cached_file

    variant = next((v for m in REGISTRY for v in m.variants if v.hf_id == repo_id), None)
    revision = variant_revision(variant) if variant is not None else None
    if variant is None or revision is None:
        return None
    if variant.platform != "mlx":
        cache_dir = None
    bare_repo = repo_id.split(":", 1)[0]
    if variant.hub_files:
        found_paths: list[Path] = []
        for name in variant.hub_files:
            cached_path = hub_pins._cached_file(bare_repo, name, revision, cache_dir)
            if cached_path is None:
                return (
                    f"will download revision {revision[:8]} (~{variant.approx_download_gb:.1f} GB)"
                )
            found_paths.append(Path(cached_path))
        for path in found_paths:
            # Validate real cached files on disk (unit tests that stub _cached_file
            # return fake string paths that do not exist on disk).
            if (path.exists() or path.is_symlink()) and (problem := validate_cached_file(path)):
                return f"damaged ({path.name}: {problem})"
        return f"cached (revision {revision[:8]})"
    state = _snapshot_weights_state(bare_repo, revision, cache_dir)
    if state == "cached":
        return f"cached (revision {revision[:8]})"
    if state is not None:
        return state
    return f"will download revision {revision[:8]} (~{variant.approx_download_gb:.1f} GB)"


def _snapshot_weights_state(repo_id: str, revision: str, cache_dir: str | None) -> str | None:
    """``'cached'``, ``'damaged (...)'``, or ``None`` (missing) for safetensors at *revision*."""
    import json

    from huggingface_hub import constants

    from bibr.utils.hf_cache import safe_snapshot_child, validate_cached_file

    root = Path(cache_dir) if cache_dir else Path(constants.HF_HUB_CACHE)
    snapshot = root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
    try:
        index = safe_snapshot_child(snapshot, "model.safetensors.index.json")
        if index is not None and (index.exists() or index.is_symlink()):
            if err := validate_cached_file(index):
                return f"damaged ({index.name}: {err})"
            shards = sorted(
                set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            )
            if not shards:
                return None
            for name in shards:
                shard_path = safe_snapshot_child(snapshot, name)
                if shard_path is None:
                    return f"damaged ({index.name}: uncontained shard path {name!r})"
                if not shard_path.exists():
                    return None
                if err := validate_cached_file(shard_path):
                    return f"damaged ({name}: {err})"
            return "cached"
        files = sorted(snapshot.glob("*.safetensors"))
        existing = [p for p in files if p.exists()]
        if not existing:
            return None
        for path in existing:
            if err := validate_cached_file(path):
                return f"damaged ({path.name}: {err})"
        return "cached"
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return None


def _snapshot_has_weights(repo_id: str, revision: str, cache_dir: str | None) -> bool:
    """Whether the HF cache holds valid safetensors weights of *repo_id* at commit *revision*."""
    return _snapshot_weights_state(repo_id, revision, cache_dir) == "cached"


def _hub_or_local(model_id: str) -> str:
    """*model_id* as the cache check reads it: a Hub id as is, a local path as a local bundle."""
    from bibr.utils.ml_runtime import is_hub_repo_id

    if is_hub_repo_id(model_id.partition(":")[0], warn=False):
        return model_id
    return f"local bundle: {model_id}"


def _dry_run_model_specs(
    config: ResolvedRunConfig,
    seg_strategy: str,
    parse_strategy: str,
    *,
    needs_ocr: bool,
    reads_docx: bool = False,
) -> list[tuple[str, str]]:
    """``(label, repo_id)`` for every model this run's resolved config implies.

    *needs_ocr* says that the inputs include a PDF, *reads_docx* a Word file:
    the models that read a page, its front matter or the geometry of its
    reference list are not loaded for the other kinds.
    """
    from bibr.config import Settings, snapshot_settings
    from bibr.run_mode import run_settings
    from bibr.utils.ml_runtime import torch_available

    specs: list[tuple[str, str]] = []
    if needs_ocr:
        # The ONNX bundle is what a core install (ML_RUNTIME=auto) loads for layout.
        layout_id = Settings.layout.model_id
        if Settings.ml.runtime != "torch" and Settings.layout.onnx_model_id:
            layout_id = Settings.layout.onnx_model_id
        specs.append(("layout (PP-DocLayout)", layout_id))
    specs.append(
        ("sentence segmenter (wtpsplit)", display_wtpsplit_repo_id(Settings.WTPSPLIT_MODEL))
    )

    ml = Settings.ml
    # The trained classifiers run on ONNX Runtime (core install) or torch, and
    # none of them is used at all under --no-llm (lookup-only alias path — see
    # post_parse.py ``_classify_sections``).
    if not config.no_llm and (ml.runtime != "torch" or torch_available()):
        for label, model_id in (
            ("section classifier", ml.section_classifier_model_id),
            ("paper classifier", ml.paper_classifier_model_id),
            ("front-role classifier", ml.front_role_model_id if needs_ocr else None),
        ):
            if model_id:
                specs.append((label, _hub_or_local(model_id)))
    # Title, authors and abstract: from the front-matter tagger alone in standard mode, and
    # from it first where the LLM runs on this machine.
    run_ml = run_settings(
        snapshot_settings(Settings),
        mode=config.mode,
        llm_backend=getattr(config, "llm_backend", "cloud"),
        no_llm=config.no_llm,
    ).ml
    fronted = needs_ocr or (reads_docx and config.mode == "standard")
    if fronted and run_ml.front_tagger_mode != "off" and ml.front_tagger_model_id:
        specs.append(("front-matter tagger", _hub_or_local(ml.front_tagger_model_id)))
    # The statement tagger is enabled by default and runs in every mode except --no-llm.
    if not config.no_llm and ml.statement_tagger_model_id:
        specs.append(("statement tagger", _hub_or_local(ml.statement_tagger_model_id)))

    # Reference seg/parse models run in both standard and XL modes whenever
    # --no-llm is not set and --refs is not off.
    if not config.no_llm and parse_strategy != "off":
        if seg_strategy == "geom" and needs_ocr:
            specs.append((_GEOM_SEGMENTER_LABEL, Settings.REF_GEOM_SEG_MODEL_ID))
            if Settings.REF_GEOM_TAGGER_MODEL_ID:
                specs.append((_GEOM_TAGGER_LABEL, _hub_or_local(Settings.REF_GEOM_TAGGER_MODEL_ID)))
        elif seg_strategy == "crf" and Settings.REF_TEXT_SEG_MODEL_ID:
            specs.append(("ref segmenter (text)", _hub_or_local(Settings.REF_TEXT_SEG_MODEL_ID)))
        elif seg_strategy == "crf":
            specs.append(("ref segmenter (crf)", Settings.NER_SEG_CKPT))
        # Every other strategy ends with it, when nothing else can split the list.
        if seg_strategy != "crf" and Settings.REF_TEXT_SEG_MODEL_ID and (needs_ocr or reads_docx):
            specs.append((_TEXT_SEGMENTER_LABEL, _hub_or_local(Settings.REF_TEXT_SEG_MODEL_ID)))
        if parse_strategy == "ner":
            specs.append(("ref parser (ner)", Settings.NER_PARSER_CKPT))

    if needs_ocr:
        _, ocr_weight_repo = _dry_run_ocr_model(config)
        if ocr_weight_repo:
            specs.append(("OCR weights", ocr_weight_repo))
        if (
            config.ocr_backend == "text-layer"
            and getattr(Settings.ocr, "formula_specialist", "auto") == "auto"
            and getattr(Settings.ocr, "formula_specialist_model_id", None)
        ):
            specs.append(
                (
                    FORMULA_SPECIALIST_LABEL,
                    _hub_or_local(Settings.ocr.formula_specialist_model_id),
                )
            )
        if (
            config.ocr_backend == "text-layer"
            and getattr(Settings.ocr, "table_specialist", "auto") == "auto"
            and getattr(Settings.ocr, "table_specialist_model_id", None)
        ):
            from bibr.utils.model_overrides import table_model

            specs.append(
                (
                    TABLE_SPECIALIST_LABEL,
                    _hub_or_local(table_model(Settings)[0]),
                )
            )
    if config.uses_llm:
        from bibr.local.pipeline import LOCAL_LLM_BACKENDS

        if config.llm_backend in LOCAL_LLM_BACKENDS:
            llm_weight_repo = _managed_llm_weight_repo(config.llm_backend, Settings)
            if llm_weight_repo:
                specs.append(("LLM weights", llm_weight_repo))

    return specs


def _on_demand(label: str, config: ResolvedRunConfig) -> bool:
    """Whether the run loads this model only when a paper calls for it.

    The display-formula and table readers, the geometry segmenter behind the line
    tagger that is asked first, the last resort for splitting a reference list, and
    with OCR the line tagger itself, which reads the lines of the PDF's own text.
    Counted among a run's downloads, they brought "First run: downloading 2 models"
    back on every run until some paper had needed each of them.
    """
    from bibr.config import Settings

    if label == _GEOM_SEGMENTER_LABEL:
        return bool(Settings.REF_GEOM_TAGGER_MODEL_ID)
    if label == _GEOM_TAGGER_LABEL:
        return config.ocr_backend != "text-layer"
    return label in (_TEXT_SEGMENTER_LABEL, FORMULA_SPECIALIST_LABEL, TABLE_SPECIALIST_LABEL)


_SIZE_TEXT = re.compile(r"~([\d.]+)(?:-([\d.]+))?\s*(GB|MB)")


def _status_size_mb(status: str) -> float | None:
    """The (upper-bound) download size a cache status names, in MB, or ``None``."""
    found = _SIZE_TEXT.search(status)
    if found is None:
        return None
    amount = float(found.group(2) or found.group(1))
    return amount * 1000 if found.group(3) == "GB" else amount


def download_total(statuses: list[str]) -> str:
    """``3 models (about 1.2 GB and 1 of unknown size)`` for the "will download" *statuses*."""
    sizes = [_status_size_mb(status) for status in statuses]
    known = sum(size for size in sizes if size is not None)
    unknown = sum(1 for size in sizes if size is None)
    total = f"{known / 1000:.1f} GB" if known >= 1000 else f"{known:.0f} MB"
    extra = f" and {unknown} of unknown size" if unknown else ""
    noun = "model" if len(statuses) == 1 else "models"
    return f"{len(statuses)} {noun} (about {total}{extra})"


def _cache_kwargs_for_row(label: str, config: ResolvedRunConfig) -> dict[str, str | None]:
    """Backend kwargs scoping custom Rapid-MLX caches strictly to Rapid-MLX OCR/LLM rows."""
    if label == "LLM weights":
        return {"llm_backend": config.llm_backend}
    if label == "OCR weights":
        resolved_ocr = _resolved_ocr_backend(config)
        if resolved_ocr in _RAPID_MLX_OCR_BACKENDS:
            return {"llm_backend": None, "ocr_backend": resolved_ocr}
        return {"llm_backend": None}
    return {"llm_backend": None}


def model_rows(
    config: ResolvedRunConfig, files: Sequence[Path], *, on_demand: bool
) -> list[tuple[str, str, str]]:
    """``(label, repo_id, cache status)`` of the models a run on *files* loads, nothing fetched.

    With *on_demand* the ones that only some papers need, else the ones every paper needs.
    """
    seg, parse = _dry_run_ref_strategies(config)
    suffixes = {f.suffix.lower() for f in files}
    specs = _dry_run_model_specs(
        config, seg, parse, needs_ocr=".pdf" in suffixes, reads_docx=".docx" in suffixes
    )
    return [
        (label, repo_id, _hf_cache_status(repo_id, **_cache_kwargs_for_row(label, config)))
        for label, repo_id in specs
        if _on_demand(label, config) == on_demand
    ]


def is_missing(row: tuple[str, str, str]) -> bool:
    """Whether a row of :func:`model_rows` is a model still to be fetched."""
    return row[2].startswith("will download")


def is_damaged(row: tuple[str, str, str]) -> bool:
    """Whether a row of :func:`model_rows` has damaged or truncated cached files."""
    return row[2].startswith("damaged")


def is_unknown(row: tuple[str, str, str]) -> bool:
    """Whether a row of :func:`model_rows` could not have its cache state verified."""
    return row[2].startswith("cache state unknown")


def _missing_models(
    config: ResolvedRunConfig, files: Sequence[Path], *, on_demand: bool
) -> list[tuple[str, str, str]]:
    try:
        rows = model_rows(config, files, on_demand=on_demand)
    except Exception:  # noqa: BLE001 — the announcement must not fail the run it announces
        return []
    return [row for row in rows if is_missing(row)]


def _no_model_yet(config: ResolvedRunConfig, files: Sequence[Path]) -> bool:
    """Whether this computer has none of the models that every paper needs."""
    try:
        return all(is_missing(row) for row in model_rows(config, files, on_demand=False))
    except Exception:  # noqa: BLE001 — as in _missing_models
        return False


def pending_downloads(
    config: ResolvedRunConfig, files: Sequence[Path]
) -> list[tuple[str, str, str]]:
    """``(label, repo_id, status)`` for each model this run downloads first, nothing fetched.

    The rows ``--dry-run`` lists under Models, kept to the ones whose cache
    status says "will download"; :func:`on_demand_downloads` has the ones only
    some papers need. A cache that cannot be read yields none: the notice is a
    courtesy and never a reason to stop.
    """
    return _missing_models(config, files, on_demand=False)


def on_demand_downloads(
    config: ResolvedRunConfig, files: Sequence[Path]
) -> list[tuple[str, str, str]]:
    """The rows of :func:`pending_downloads` for the models only some papers need."""
    return _missing_models(config, files, on_demand=True)


def _would_download(statuses: list[str]) -> str:
    """A plan's sentence for the "will download" *statuses*."""
    from bibr.utils.hf_cache import FETCH_MODELS_HINT, hub_offline

    if hub_offline():
        return (
            f"{download_total(statuses)} not on this computer, and HF_HUB_OFFLINE is set: "
            f"nothing can be downloaded. {FETCH_MODELS_HINT}"
        )
    return f"Would download {download_total(statuses)} on the first run; later runs use the cache."


def download_plan_lines(config: ResolvedRunConfig, files: Sequence[Path]) -> list[str]:
    """What a plan says about the models still to fetch: one line, or none on a warm cache."""
    pending = pending_downloads(config, files)
    return [_would_download([status for *_, status in pending])] if pending else []


def format_download_notice(
    pending: list[tuple[str, str, str]],
    on_demand: Sequence[tuple[str, str, str]] = (),
    *,
    first_run: bool = True,
) -> list[str]:
    """Rich lines announcing the downloads in *pending*, with the total and each model's size.

    The models in *on_demand* get one line below them and no notice of their
    own: online they are fetched if a paper needs them. Offline they count,
    because then nothing can fetch them. Without *first_run* the computer has
    some of the models already, so what is missing may be new in this version,
    or no paper has needed it so far.
    """
    from bibr.utils.hf_cache import FETCH_MODELS_HINT, hub_offline

    offline = hub_offline()
    if offline:
        pending = [*pending, *on_demand]
    if not pending:
        return []

    if offline:
        count = len(pending)
        lines = [
            f"  [yellow]![/yellow] {count} model{'s are' if count != 1 else ' is'} not in the "
            "cache and HF_HUB_OFFLINE is set, so nothing can be downloaded: what needs "
            f"{'them' if count != 1 else 'it'} runs without or fails. {FETCH_MODELS_HINT}"
        ]
    elif not first_run:
        total = download_total([s for *_, s in pending])
        lines = [
            f"  [yellow]↓[/yellow] {total} {'is' if len(pending) == 1 else 'are'} not on this "
            f"computer yet. bibr downloads {'it' if len(pending) == 1 else 'each'} when a paper "
            "first needs it."
        ]
    else:
        lines = [
            "  [yellow]↓[/yellow] First run: downloading "
            f"{download_total([s for *_, s in pending])}. "
            "They are cached, so later runs start without this."
        ]
    for label, repo_id, status in pending:
        lines.append(
            f"    [dim]{escape(label)}: {escape(repo_id)} {ui.SEP} {shown_size(status)}[/dim]"
        )
    if on_demand and not offline:
        rest = ", ".join(f"{escape(label)} {shown_size(row)}" for label, _, row in on_demand)
        lines.append(f"    [dim]Later, only if a paper needs them: {rest}[/dim]")
    return lines


def shown_size(status: str) -> str:
    found = _SIZE_TEXT.search(status)
    return found.group(0) if found else "size unknown"


def announce_downloads(config: ResolvedRunConfig, files: Sequence[Path], console) -> None:
    """Say what is about to be downloaded, with the total, before the first byte moves.

    Silent on a warm cache. When something is pending and stderr is a terminal,
    the download progress bars that follow carry the model's name; piped, there
    are no bars (``_suppress_progress_bars_if_not_tty``) and the notice is the
    whole record.
    """
    from bibr.utils.hf_cache import name_download_bars

    pending = pending_downloads(config, files)
    on_demand = on_demand_downloads(config, files)
    first_run = bool(pending) and _no_model_yet(config, files)
    for line in format_download_notice(pending, on_demand, first_run=first_run):
        console.print(line, soft_wrap=True)
    if pending or on_demand:
        name_download_bars(True)


def _dry_run_output_destinations(
    args,
    files: list[Path],
    *,
    is_batch: bool,
    manifest_outputs: list[Path] | None = None,
) -> list[str]:
    """Resolved output path per file, without creating any directory.

    Mirrors the derivation ``_write_chunk_results`` uses at write time
    (``_resolve_single_output_path`` for single-file, ``<dir>/<stem>.json``
    for batch) but never calls ``_prepare_output_path`` — that helper's
    ``mkdir`` is exactly the side effect a preview must not have.
    """
    if manifest_outputs is not None:
        return [
            f"{source.name} -> {destination}"
            for source, destination in zip(files, manifest_outputs, strict=True)
        ]
    if args.output is None:
        return [f"{f.name} -> stdout" for f in files] if is_batch else ["stdout (no -o given)"]
    output_path = Path(args.output)
    if is_batch:
        return [f"{f.name} -> {output_path / f'{f.stem}.json'}" for f in files]
    if args.output.endswith(("/", "\\")):
        # Same directory intent ``_prepare_output_path`` acts on at write
        # time (it creates the directory there; the preview must not).
        return [f"{files[0].name} -> {output_path / f'{files[0].stem}.json'}"]
    target = _resolve_single_output_path(output_path, files[0])
    return [f"{files[0].name} -> {target}"]


def _print_dry_run_plan(
    args,
    config: ResolvedRunConfig,
    files: list[Path],
    *,
    is_batch: bool,
    manifest_outputs: list[Path] | None = None,
    blockers: list[str] | None = None,
) -> None:
    """Print the full resolved run plan and return — the ``--dry-run`` payload.

    Lines that embed a raw file path use plain ``print()`` rather than
    ``console.print()`` — Rich hard-wraps long lines at the terminal width
    with no regard for word boundaries, which can split a long absolute path
    mid-character (same reasoning as the stem-collision guard above). Model
    rows carry status glyphs, so they go through the console with
    ``soft_wrap=True`` — markup is rendered, but long lines are left for the
    terminal to wrap instead of being split by Rich.
    """
    from rich.console import Console

    out = Console()
    seg_strategy, parse_strategy = _dry_run_ref_strategies(config)
    suffixes = {f.suffix.lower() for f in files}

    ui.brand_header(
        out,
        f"bibr chew {ui.SEP} dry run",
        subtitle="plan preview — nothing will be processed",
    )

    ui.section(out, f"Input ({len(files)})")
    for f in files[:5]:
        print(f"  {f}")
    if len(files) > 5:
        print(f"  … and {len(files) - 5} more")

    # Model names and paths come from the user: a "[/x]" in one would raise
    # MarkupError.
    ui.section(out, "Plan")
    out.print(ui.kv("mode", escape(_dry_run_mode_label(config))), soft_wrap=True)
    for index, line in enumerate(_dry_run_ocr_lines(config)):
        out.print(ui.kv("" if index else "ocr", escape(line)), soft_wrap=True)
    out.print(ui.kv("llm", _dry_run_llm_label(config)))
    from bibr.run_mode import describe_ref_strategies

    refs_value = "disabled (--no-llm)"
    if not config.no_llm:
        refs_value = describe_ref_strategies(seg_strategy, parse_strategy)
    out.print(ui.kv("refs", refs_value))
    enrich_lines = _dry_run_enrichment_lines(config, parse_strategy)
    crossref_value = enrich_lines[0].split(": ", 1)[-1]
    extras = [line.strip().replace(": ", " ", 1) for line in enrich_lines[1:]]
    if extras:
        crossref_value += f" {ui.SEP} " + f" {ui.SEP} ".join(extras)
    # soft_wrap: the reason text ("off by default; enable with ...") plus a
    # resolver URL can exceed a narrow terminal, and Rich would otherwise
    # hard-wrap it mid-token.
    out.print(ui.kv("crossref", crossref_value), soft_wrap=True)
    out.print(ui.kv("memory", _dry_run_memory_mode_label(args, config)))

    ui.section(out, "Models")
    specs = _dry_run_model_specs(
        config,
        seg_strategy,
        parse_strategy,
        needs_ocr=".pdf" in suffixes,
        reads_docx=".docx" in suffixes,
    )
    if not specs:
        out.print("  [dim]none[/dim]")
    downloads: list[str] = []
    for label, repo_id in specs:
        status = _hf_cache_status(repo_id, **_cache_kwargs_for_row(label, config))
        if status.startswith("cached") or status == "available locally":
            mark = f"[green]{ui.OK}[/green]"
        elif status.startswith("damaged"):
            mark = f"[red]{ui.FAIL}[/red]"
        elif status.startswith("will download"):
            mark = "[yellow]↓[/yellow]"
            if _on_demand(label, config):
                status += " if a paper needs it"
            else:
                downloads.append(status)
        else:
            mark = "[dim]?[/dim]"
        out.print(f"  {mark} {escape(f'{label}: {repo_id} — {status}')}", soft_wrap=True)
    if downloads:
        # What a fresh machine needs to hear before it commits to the run.
        out.print(f"  [dim]{escape(_would_download(downloads))}[/dim]", soft_wrap=True)

    ui.section(out, "Output")
    for line in _dry_run_output_destinations(
        args,
        files,
        is_batch=is_batch,
        manifest_outputs=manifest_outputs,
    ):
        print(f"  {line}")

    if blockers:
        ui.section(out, f"Blockers ({len(blockers)})")
        for blocker in blockers:
            out.print(f"  [red]{ui.FAIL}[/red] {escape(blocker)}", soft_wrap=True)
        out.print("[dim]The real run fails on these; fix them before processing.[/dim]")

    out.print("\n[dim]Dry run — no files were processed.[/dim]")


def _dry_run_cloud_credential_blocker() -> str | None:
    """Missing-key verdict for a cloud LLM without building a client.

    ``--dry-run`` previews without touching any client machinery (no
    httpx, no model loads), so it cannot call ``preflight_credentials``
    (that builds a real provider client). This mirrors each bundled
    provider adapter's key lookup verbatim — same Settings fields, same
    messages (see ``bibr/clients/providers/*.py``) — and returns ``None``
    when the real run's check would pass. Third-party providers stay the
    real run's job to vet.
    """
    from bibr.clients import providers
    from bibr.config import snapshot_settings

    # A concrete snapshot, not the lazy proxy: ``providers.get`` takes a
    # ``GlobalSettings | None`` (see ``llm._get_provider``), and the copy
    # freezes the same values the real run's credential check reads.
    effective = snapshot_settings()
    name = (effective.llm.provider or "").lower()
    try:
        providers.get(name, settings=effective)
    except ValueError as exc:
        return str(exc)
    llm = effective.llm
    key, base_url = llm.api_key, None
    if name == "google":
        key = key or effective.GOOGLE_API_KEY
        if not key:
            return (
                "Google API key required. Set LLM_API_KEY or GOOGLE_API_KEY environment variable."
            )
    elif name == "anthropic":
        key = key or effective.ANTHROPIC_API_KEY
        if not key:
            return (
                "Anthropic API key required. "
                "Set LLM_API_KEY or ANTHROPIC_API_KEY environment variable."
            )
    elif name == "groq":
        key = key or effective.GROQ_API_KEY
        if not key:
            return "Groq API key required. Set LLM_API_KEY or GROQ_API_KEY environment variable."
    elif name == "openai":
        base_url = llm.base_url
        if not key and not base_url:
            return "OpenAI API key required. Set LLM_API_KEY environment variable."
    from bibr.utils.hosts import refuse_plaintext_llm_key

    try:
        refuse_plaintext_llm_key(
            base_url, key, allow_insecure_http=llm.allow_insecure_http, provider=name
        )
    except ValueError as exc:
        return str(exc)
    from bibr.clients.sdk_extras import missing_llm_sdk

    # The adapters' next check: the provider's SDK extra is installed.
    return missing_llm_sdk(name)


def _dry_run_blockers(config, files: list, missing_count: int) -> list[str]:
    """Cheap preflight verdicts for ``--dry-run``: blockers the real run exits 1 on.

    Covers missing inputs, LLM and reference server credentials (key lookup
    only — no client is built), the managed local-LLM backend, and the PDF
    OCR/image runtime. Nothing is constructed or downloaded; every probe
    is local and cheap.
    """
    blockers: list[str] = []
    if missing_count:
        blockers.append(f"{missing_count} input(s) not found — the real run counts them as errors.")
    if config.uses_llm and config.llm_backend == "cloud":
        credential_blocker = _dry_run_cloud_credential_blocker()
        if credential_blocker is not None:
            blockers.append(credential_blocker)
    if config.uses_llm:
        from bibr.clients.ref_llm import preflight_key
        from bibr.config import snapshot_settings

        try:
            preflight_key(snapshot_settings(), config.refs)
        except ValueError as exc:
            blockers.append(str(exc))
    from bibr.local.pipeline import LOCAL_LLM_BACKENDS

    if config.uses_llm and config.llm_backend in LOCAL_LLM_BACKENDS:
        err = _preflight_local_backend(config.llm_backend)
        if err:
            blockers.append(err)
    if any(p.suffix.lower() == ".pdf" for p in files):
        opencv_problem = _preflight_opencv()
        if opencv_problem is not None:
            message, repair = opencv_problem
            blockers.append(f"{message} (repair with: {repair})")
        ocr_reason = _preflight_ocr_runtime(config)
        if ocr_reason is not None:
            blockers.append(ocr_reason)
    from bibr.config import Settings, snapshot_settings
    from bibr.run_mode import run_settings
    from bibr.utils.model_overrides import check_model_overrides

    try:
        ov_settings = run_settings(
            snapshot_settings(Settings),
            mode=getattr(config, "mode", "xl"),
            llm_backend=getattr(config, "llm_backend", "cloud"),
            no_llm=getattr(config, "no_llm", False) is True,
        )
        if getattr(config, "refs", None):
            ov_settings.REF_PARSE_STRATEGY = config.refs
        if getattr(config, "ref_seg", None):
            ov_settings.REF_SEG_STRATEGY = config.ref_seg
        ov_problems, _ = check_model_overrides(
            ov_settings,
            load=False,
            memory_mode=getattr(config, "memory_mode", None),
            no_llm=getattr(config, "no_llm", False) is True,
        )
        if ov_problems:
            blockers.append("Model override problem: " + "; ".join(ov_problems))
    except Exception as exc:  # noqa: BLE001 - dry-run reports, never crashes
        blockers.append(f"Model override problem: {exc}")
    return blockers

"""Shared wtpsplit-lite SaT sentence-segmenter core.

``BaseSentenceSegmenter`` owns model loading (ONNX provider selection, GPU
memory cap, warmup) and the sync split core with OOM-halving retry. Variants
layer concurrency + lifecycle on top — ``bibr.local.segmenter`` serializes via
a per-loop asyncio lock and supports ``unload()``, while
``bibr.serve.deployments.segmenter`` coalesces concurrent requests through a
GpuBatcher.
"""

import hashlib
import json
import logging
import math
import re
import threading
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from bibr.config import GlobalSettings, snapshot_settings
from bibr.utils.gpu_fault import local_cuda, raise_if_gpu_lost
from bibr.utils.ml_runtime import is_hub_repo_id
from bibr.utils.wide_stops import cut_behind_wide_stops

logger = logging.getLogger(__name__)
_FALLBACK_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
# Sentence-ending punctuation that can trigger a split inside a single line.
# Used by _is_trivial_single_sentence to skip SaT on short single-clause lines
# that contain zero internal punctuation (100% parity verified on real papers).
# "．" counts behind hiragana only: elsewhere it stands in numbers and labels ("図１．方法").
_TRIVIAL_INTERNAL_PUNCT_RE = re.compile(r"[.!?。！？｡…;\n\r]|(?<=[\u3041-\u3096])．")
_TRIVIAL_TRAILING_CLOSERS = " \t\u00a0)]}'\"”’»"
_TRIVIAL_TRAILING_END = ".!?。！？．｡"
_TRIVIAL_MAX_CHARS = 300


def _is_trivial_single_sentence(text: object) -> bool:
    """True when *text* is a short single-line string with no internal sentence punctuation.

    Such strings (headings, single-clause captions, short single sentences with at
    most one terminal period/question/exclamation mark) never split in SaT.
    """
    if not isinstance(text, str) or not text or len(text) > _TRIVIAL_MAX_CHARS:
        return False
    stripped = text.rstrip(_TRIVIAL_TRAILING_CLOSERS)
    if not stripped:
        return True
    if stripped[-1] in _TRIVIAL_TRAILING_END:
        stripped = stripped[:-1]
    return _TRIVIAL_INTERNAL_PUNCT_RE.search(stripped) is None


_SEGMENTER_MANIFEST = "segmenter_manifest.json"
_SEGMENTER_STAGING_MANIFEST = "segmenter_staging.json"
_TOKENIZER_MODEL = "FacebookAI/xlm-roberta-base"
#: SaT's own default tokenizer id, spelled as wtpsplit-lite spells it so the
#: runtime opens the HF cache entry ``scripts/prefetch_segmenter.py`` bakes.
_SAT_BASE_TOKENIZER = "facebookAI/xlm-roberta-base"
# Pinned so a cached copy is used with no request: an unpinned ``main`` is asked
# about on every start. The tokenizer files of this repo have not changed since.
_SAT_BASE_TOKENIZER_REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
_TOKENIZER_FILES = {
    "tokenizer/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/sentencepiece.bpe.model",
}
_SEALED_RUNTIME_FILES = {
    "model.onnx",
    "model_optimized.onnx",
    "config.json",
} | _TOKENIZER_FILES
_SEALED_PATH_FIELDS = {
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
}


def _validate_threshold(value: object, *, source: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Sentence-segmenter threshold from {source} must be a number in [0, 1]")
    threshold = float(value)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Sentence-segmenter threshold from {source} must be in [0, 1]")
    return threshold


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _local_bundle_file(model_dir: Path, value: object, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Sentence-segmenter manifest {field} must be a relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Sentence-segmenter manifest {field} escapes the bundle")
    path = model_dir / relative
    current = model_dir
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Sentence-segmenter manifest {field} uses a symlink")
    if not path.is_file():
        raise ValueError(f"Sentence-segmenter manifest {field} is missing: {value}")
    return path


def _validate_sealed_manifest(
    model_dir: Path, manifest: dict[str, Any]
) -> tuple[float, str, int, int]:
    required = {
        "schema_version",
        "threshold",
        "model_revision",
        "tokenizer_model",
        "tokenizer_revision",
        "tokenizer_checksums",
        "language_scope",
        "windowing",
        "checksums",
    }
    required.update(_SEALED_PATH_FIELDS)
    missing = sorted(required - set(manifest))
    if missing:
        raise ValueError(f"Sentence-segmenter manifest is missing: {', '.join(missing)}")
    if manifest["schema_version"] != 1 or manifest["language_scope"] != "en":
        raise ValueError("Sentence-segmenter manifest must be schema 1 with language_scope en")
    if manifest["tokenizer_model"] != _TOKENIZER_MODEL:
        raise ValueError(f"Sentence-segmenter manifest tokenizer_model must be {_TOKENIZER_MODEL}")
    tokenizer_revision = manifest["tokenizer_revision"]
    if (
        not isinstance(tokenizer_revision, str)
        or re.fullmatch(r"[0-9a-f]{40}", tokenizer_revision) is None
    ):
        raise ValueError(
            "Sentence-segmenter manifest tokenizer_revision must be a 40-character "
            "lowercase hexadecimal revision"
        )
    threshold = _validate_threshold(
        manifest["threshold"], source=str(model_dir / _SEGMENTER_MANIFEST)
    )
    windowing = manifest["windowing"]
    if not isinstance(windowing, dict) or set(windowing) != {"block_size", "eval_stride"}:
        raise ValueError(
            "Sentence-segmenter manifest windowing must define only block_size and eval_stride"
        )
    block_size = windowing["block_size"]
    eval_stride = windowing["eval_stride"]
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or not isinstance(eval_stride, int)
        or isinstance(eval_stride, bool)
        or block_size <= 0
        or eval_stride <= 0
        or eval_stride > block_size
    ):
        raise ValueError("Sentence-segmenter manifest windowing values are invalid")

    declared = {field: manifest[field] for field in _SEALED_PATH_FIELDS}
    for field, expected in _SEALED_PATH_FIELDS.items():
        if declared[field] != expected:
            raise ValueError(
                f"Sentence-segmenter manifest {field} must use canonical path {expected}"
            )
    if len(set(declared.values())) != len(declared):
        raise ValueError("Sentence-segmenter manifest artifact paths must be distinct")
    if set(declared.values()) & (_SEALED_RUNTIME_FILES | {_SEGMENTER_MANIFEST}):
        raise ValueError("Sentence-segmenter manifest artifact paths overlap runtime files")
    for field, relative in declared.items():
        _local_bundle_file(model_dir, relative, field=field)

    bundle_paths = list(model_dir.rglob("*"))
    if symlinks := sorted(
        path.relative_to(model_dir).as_posix() for path in bundle_paths if path.is_symlink()
    ):
        raise ValueError("Sentence-segmenter bundle contains symlink files: " + ", ".join(symlinks))
    actual_files = {
        path.relative_to(model_dir).as_posix() for path in bundle_paths if path.is_file()
    }
    expected_files = _SEALED_RUNTIME_FILES | set(declared.values()) | {_SEGMENTER_MANIFEST}
    if unexpected_files := sorted(actual_files - expected_files):
        raise ValueError(
            "Sentence-segmenter bundle contains unexpected files: " + ", ".join(unexpected_files)
        )

    checksums = manifest["checksums"]
    if not isinstance(checksums, dict) or not checksums:
        raise ValueError("Sentence-segmenter manifest checksums must be a non-empty object")
    required_checksums = expected_files - {_SEGMENTER_MANIFEST}
    if not all(isinstance(relative, str) for relative in checksums):
        raise ValueError("Sentence-segmenter manifest checksum paths must be strings")
    if set(checksums) != required_checksums:
        raise ValueError("Sentence-segmenter manifest must checksum every bundle file exactly")
    for relative, expected in checksums.items():
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(character not in "0123456789abcdef" for character in expected)
        ):
            raise ValueError(f"Sentence-segmenter manifest checksum is invalid: {relative}")
        path = _local_bundle_file(model_dir, relative, field=f"checksums[{relative}]")
        if _sha256(path) != expected:
            raise ValueError(f"Sentence-segmenter bundle checksum mismatch: {relative}")

    tokenizer_checksums = manifest["tokenizer_checksums"]
    if not isinstance(tokenizer_checksums, dict) or set(tokenizer_checksums) != _TOKENIZER_FILES:
        raise ValueError(
            "Sentence-segmenter manifest tokenizer_checksums must contain exactly: "
            + ", ".join(sorted(_TOKENIZER_FILES))
        )
    # Every file was hashed against ``checksums`` above (the ONNX graphs are
    # hundreds of MB); these two checks compare against that verified value.
    for relative, expected in tokenizer_checksums.items():
        if expected != checksums[relative]:
            raise ValueError(f"Sentence-segmenter tokenizer checksum mismatch: {relative}")

    revision = manifest["model_revision"]
    if revision != checksums["model_optimized.onnx"]:
        raise ValueError(
            "Sentence-segmenter manifest model_revision does not match model_optimized.onnx"
        )
    return threshold, revision, block_size, eval_stride


#: Hub revisions for audited default segmenters. Other Hub models load ``main``
#: unless ``WTPSPLIT_MODEL_REVISION`` pins them.
_WTPSPLIT_PINNED_REVISIONS: dict[str, str] = {
    "scienceverse/bibr-sat-6l-sm-v31": "4e99a8878d1775a5acd48e503f9ffcc4231935c0",
    "sat-6l-sm": "d85d2b6ddfb19036c4c8e8b3b7ca45da684b0905",
}


@dataclass(frozen=True)
class _PinnedHubSegmenterDefaults:
    threshold: float
    block_size: int
    eval_stride: int


#: Calibrated inference defaults for audited Hub segmenter commits that differ
#: from wtpsplit-lite's built-in defaults (threshold=0.25, 512/64). Explicit
#: constructor arguments and ``WTPSPLIT_THRESHOLD`` / ``WTPSPLIT_BLOCK_SIZE`` /
#: ``WTPSPLIT_STRIDE`` always take precedence.
_WTPSPLIT_PINNED_DEFAULTS: dict[str, _PinnedHubSegmenterDefaults] = {
    "scienceverse/bibr-sat-6l-sm-v31": _PinnedHubSegmenterDefaults(
        threshold=0.85,
        block_size=256,
        eval_stride=128,
    ),
}


@dataclass(frozen=True)
class ResolvedSegmenterModel:
    """Resolved wtpsplit model source and optional local bundle metadata."""

    model_name: str
    hub_prefix: str | None
    is_local: bool
    #: Hub revision to load (``None`` = the repo head); local bundles use the manifest.
    revision: str | None = None
    manifest_threshold: float | None = None
    manifest_revision: str | None = None
    manifest_block_size: int | None = None
    manifest_eval_stride: int | None = None
    default_threshold: float | None = None
    default_block_size: int | None = None
    default_eval_stride: int | None = None
    tokenizer_name_or_path: str | None = None

    @property
    def source(self) -> str:
        if self.is_local:
            return f"local:{self.model_name}"
        return f"huggingface:{self.repo_id}"

    @property
    def repo_id(self) -> str:
        if self.hub_prefix is None:
            return self.model_name
        return f"{self.hub_prefix}/{self.model_name}"


def _read_local_manifest(
    model_dir: Path,
) -> tuple[float | None, str | None, int | None, int | None]:
    manifest_path = model_dir / _SEGMENTER_MANIFEST
    if not manifest_path.is_file():
        return None, None, None, None
    if manifest_path.is_symlink():
        raise ValueError(f"Sentence-segmenter manifest {manifest_path} uses a symlink")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Could not read sentence-segmenter manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Sentence-segmenter manifest {manifest_path} must contain a JSON object")

    return _validate_sealed_manifest(model_dir, manifest)


@cache
def materialize_hub_snapshot(repo_id: str, revision: str | None) -> tuple[str, str | None]:
    """Fetch the files wtpsplit-lite opens at ``revision``; return (model dir, tokenizer dir).

    ``SaT`` is never given a Hub id: it and its config and tokenizer loaders
    try any name as a path relative to the working directory first, and its
    config loader takes no ``revision``. Download (or, for a commit hash
    already in the cache, merely locate — no network round-trip)
    ``model_optimized.onnx`` and ``config.json`` at ``revision`` (``None`` =
    the repo head) and hand ``SaT`` the snapshot directory instead. The
    tokenizer directory is ``None`` when the repo ships no ``tokenizer.json``
    (the ``sat-*`` repos); see :func:`base_tokenizer_dir`. Cached per process,
    as wtpsplit-lite caches its own Hub lookups, so a reloaded segmenter does
    not ask the Hub again.
    """
    from huggingface_hub.errors import EntryNotFoundError

    from bibr.utils.hf_cache import hf_download_or_cached

    onnx_path = Path(hf_download_or_cached(repo_id, "model_optimized.onnx", revision))
    config_path = Path(hf_download_or_cached(repo_id, "config.json", revision))
    if config_path.parent != onnx_path.parent:
        raise RuntimeError(
            f"Pinned wtpsplit files for {repo_id}@{revision} resolved to different snapshots"
        )
    try:
        tokenizer_path = Path(hf_download_or_cached(repo_id, "tokenizer.json", revision))
    except EntryNotFoundError:
        # Covers the remote 404, the offline cache miss, and the cache's own
        # record (a pinned commit that 404ed once is not asked about again) for
        # a repo that has no tokenizer.json at this commit.
        return str(onnx_path.parent), None
    return str(onnx_path.parent), str(tokenizer_path.parent)


@cache
def base_tokenizer_dir() -> str:
    """HF cache directory of the XLM-R tokenizer, for models that ship none.

    Fetched here rather than left to ``SaT``'s default, which it would look up
    as a path relative to the working directory first.
    """
    from bibr.utils.hf_cache import hf_download_or_cached

    return str(
        Path(
            hf_download_or_cached(
                _SAT_BASE_TOKENIZER, "tokenizer.json", _SAT_BASE_TOKENIZER_REVISION
            )
        ).parent
    )


def resolve_wtpsplit_model(model_name: str, revision: str | None = None) -> ResolvedSegmenterModel:
    """Resolve a short wtpsplit name, full Hub ID, or existing local bundle.

    ``revision`` pins a Hub model to a commit; unset, the default short name
    resolves to its audited commit and anything else to the repo head. A
    ``name`` or ``org/name`` is always a Hub id, never a directory of that
    name in the working directory (see :func:`is_hub_repo_id`).
    """
    local_path = Path(model_name).expanduser()
    if not is_hub_repo_id(model_name, bare_name=True) and local_path.is_dir():
        if local_path.is_symlink():
            raise ValueError(f"Sentence-segmenter bundle {local_path} uses a symlink")
        if (local_path / _SEGMENTER_STAGING_MANIFEST).is_file() and not (
            local_path / _SEGMENTER_MANIFEST
        ).is_file():
            raise ValueError(
                f"Sentence-segmenter bundle {local_path} is an unsealed staging export"
            )
        normalized_path = str(local_path)
        threshold, revision, block_size, eval_stride = _read_local_manifest(local_path)
        tokenizer_dir = local_path / "tokenizer"
        if (tokenizer_dir / "tokenizer.json").is_file():
            tokenizer_name_or_path = str(tokenizer_dir)
        elif (local_path / "tokenizer.json").is_file():
            # Explicit manifestless legacy directories used a root tokenizer.
            tokenizer_name_or_path = normalized_path
        else:
            tokenizer_name_or_path = None
        return ResolvedSegmenterModel(
            model_name=normalized_path,
            hub_prefix=None,
            is_local=True,
            manifest_threshold=threshold,
            manifest_revision=revision,
            manifest_block_size=block_size,
            manifest_eval_stride=eval_stride,
            tokenizer_name_or_path=tokenizer_name_or_path,
        )
    is_full_repo_id = "/" in model_name
    pinned_revision = _WTPSPLIT_PINNED_REVISIONS.get(model_name)
    resolved_revision = revision or pinned_revision
    pinned_defaults = (
        _WTPSPLIT_PINNED_DEFAULTS.get(model_name)
        if revision is None or revision == pinned_revision
        else None
    )
    return ResolvedSegmenterModel(
        model_name=model_name,
        hub_prefix=None if is_full_repo_id else "segment-any-text",
        is_local=False,
        revision=resolved_revision,
        default_threshold=pinned_defaults.threshold if pinned_defaults is not None else None,
        default_block_size=pinned_defaults.block_size if pinned_defaults is not None else None,
        default_eval_stride=pinned_defaults.eval_stride if pinned_defaults is not None else None,
        tokenizer_name_or_path=model_name if is_full_repo_id else None,
    )


def _coerce_split_text(text: Any) -> str:
    """Normalize OCR/parser scalars before handing them to tokenizer code."""
    if isinstance(text, str):
        return text
    if text is None:
        return ""
    if isinstance(text, bytes):
        return text.decode("utf-8", errors="replace")
    return str(text)


def _runs_on_cpu_provider(session: Any) -> bool:
    """True when ``session`` runs on a CPU provider (ORT CPU or OpenVINO CPU).

    Read from the session's own provider list, whose head is the provider that
    runs the graph: a session on CUDA, or on any other accelerator, lists that
    provider first and the CPU one after it.
    """
    providers = session.get_providers()
    return bool(providers) and providers[0] in ("CPUExecutionProvider", "OpenVINOExecutionProvider")


def _is_tokenizer_textencode_error(exc: Exception) -> bool:
    return "TextEncodeInput" in str(exc)


def _fallback_split_text(text: str) -> list[str]:
    """Conservative splitter for a paragraph wtpsplit/tokenizers cannot encode."""
    text = text.strip()
    if not text:
        return []
    return [piece for piece in (p.strip() for p in _FALLBACK_SENTENCE_RE.split(text)) if piece]


_SAT_TOKENIZER_LOCK = threading.Lock()
_SAT_TOKENIZER_CACHE: dict[tuple[str, int, int], Any] = {}


def clear_sat_tokenizer_cache() -> int:
    """Release cached compact SaT tokenizers; returns count cleared."""
    with _SAT_TOKENIZER_LOCK:
        n = len(_SAT_TOKENIZER_CACHE)
        _SAT_TOKENIZER_CACHE.clear()
        return n


def _load_sat_tokenizer(sat_mod: Any, tokenizer_name_or_path: str | Path) -> Any:
    """Load ``XLMRobertaTokenizerFast`` backed by our compact mmap Unigram engine.

    Respects test monkeypatches of ``XLMRobertaTokenizerFast.from_pretrained`` and
    falls back cleanly to ``wtpsplit_lite``'s Rust loader when compact tokenizers
    are disabled or the tokenizer schema is unsupported.
    """
    tok_cls = sat_mod.XLMRobertaTokenizerFast
    # Respect test monkeypatches of XLMRobertaTokenizerFast.from_pretrained.
    # The original wtpsplit_lite method is a @classmethod wrapping @functools.cache.
    raw_attr = tok_cls.__dict__.get("from_pretrained")
    is_original = isinstance(raw_attr, classmethod) and hasattr(raw_attr.__func__, "cache_clear")
    if not is_original:
        return tok_cls.from_pretrained(tokenizer_name_or_path)

    p = Path(tokenizer_name_or_path)
    if p.is_file():
        tok_json = p
    elif (p / "tokenizer.json").is_file():
        tok_json = p / "tokenizer.json"
    else:
        return tok_cls.from_pretrained(tokenizer_name_or_path)

    try:
        resolved = tok_json.resolve()
        st = resolved.stat()
    except OSError:
        return tok_cls.from_pretrained(tokenizer_name_or_path)

    cache_key = (str(resolved), st.st_size, st.st_mtime_ns)
    with _SAT_TOKENIZER_LOCK:
        hit = _SAT_TOKENIZER_CACHE.get(cache_key)
        if hit is not None:
            return hit

    from bibr.utils.compact_tokenizer import open_or_build_compact_unigram
    from bibr.utils.onnx_tokenizer import _MIN_SPEC_CACHE_BYTES, _spec_cache_dir

    compact = open_or_build_compact_unigram(
        resolved,
        cache_dir=_spec_cache_dir(),
        use_disk_cache=st.st_size >= _MIN_SPEC_CACHE_BYTES,
    )
    if compact is None:
        return tok_cls.from_pretrained(tokenizer_name_or_path)

    wrapped = tok_cls(compact)
    with _SAT_TOKENIZER_LOCK:
        existing = _SAT_TOKENIZER_CACHE.get(cache_key)
        if existing is not None:
            return existing
        _SAT_TOKENIZER_CACHE[cache_key] = wrapped
    return wrapped


def _wrap_sat_custom_session(
    sat_cls: Any,
    sat_target: str | Path,
    target_dir: Path,
    model_kwargs: dict[str, Any],
    providers: list[Any],
    session: Any,
) -> Any:
    """Construct a real ``wtpsplit_lite.SaT`` around a custom ORT-compatible session."""
    import inspect as _inspect

    sat_mod = _inspect.getmodule(sat_cls)
    if sat_mod is None:
        raise RuntimeError("wtpsplit_lite module unavailable")
    cfg_cls = sat_mod.SubwordXLMConfig
    wrapper_cls = sat_mod.SaTORTWrapper

    sat_inst = object.__new__(sat_cls)
    sat_inst.model_name_or_model = sat_target
    sat_inst.ort_providers = providers
    sat_inst.ort_kwargs = model_kwargs.get("ort_kwargs")
    sat_inst.use_lora = False
    sat_inst.tokenizer = _load_sat_tokenizer(sat_mod, model_kwargs["tokenizer_name_or_path"])
    sat_inst.model = wrapper_cls(
        cfg_cls.from_pretrained(str(target_dir)),
        session,
    )
    return sat_inst


_FAST_SAT_PATCHED = False


def _install_fast_token_to_char_probs() -> None:
    """Replace wtpsplit-lite's pure-Python per-token scatter with vectorized NumPy.

    Mathematically identical to ``wtpsplit_lite._utils.token_to_char_probs``
    (writes ``token_logits`` into ``char_probs[end - 1]`` in token order, with
    last write winning on duplicate ends), but eliminates per-token list
    allocations, float64 allocation overhead, and the Python scatter loop.
    """
    global _FAST_SAT_PATCHED
    if _FAST_SAT_PATCHED:
        return
    try:
        import numpy as np
        import wtpsplit_lite._sat as sat_mod
        import wtpsplit_lite._utils as utils_mod
    except Exception:  # noqa: BLE001 — optional/mocked wtpsplit_lite
        return

    def _fast_token_to_char_probs(text, tokens, token_logits, tokenizer, offsets_mapping):
        n_chars = len(text)
        out_dtype = (
            token_logits.dtype
            if getattr(token_logits, "dtype", None) in (np.float32, np.float16)
            else np.float32
        )
        char_probs = np.full((n_chars, token_logits.shape[1]), -np.inf, dtype=out_dtype)
        n_off = len(offsets_mapping)
        n_tok = min(len(tokens), n_off)
        if n_tok == 0 or n_chars == 0:
            return char_probs
        if isinstance(tokens[0], str):
            specials = {tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token}
            valid_idx = np.fromiter(
                (i for i in range(n_tok) if tokens[i] not in specials),
                dtype=np.intp,
            )
            if valid_idx.size == 0:
                return char_probs
            ends = np.fromiter(
                (offsets_mapping[i][1] - 1 for i in valid_idx),
                dtype=np.intp,
                count=valid_idx.size,
            )
            char_probs[ends] = token_logits[valid_idx]
        else:
            ends = np.fromiter(
                (offsets_mapping[i][1] - 1 for i in range(n_tok)),
                dtype=np.intp,
                count=n_tok,
            )
            char_probs[ends] = token_logits[:n_tok]
        return char_probs

    sat_mod.token_to_char_probs = _fast_token_to_char_probs
    utils_mod.token_to_char_probs = _fast_token_to_char_probs
    _FAST_SAT_PATCHED = True


def _open_sat_with_cache(
    sat_cls: Any,
    sat_target: str | Path,
    model_kwargs: dict[str, Any],
    providers: list[Any],
    *,
    allow_mlx: bool = True,
) -> Any:
    """Open ``wtpsplit_lite.SaT``, on the CPU around the session ``create_session`` opens.

    SaT opens ``model_optimized.onnx`` of a directory itself, so it would miss the
    rewritten graph and the graph cache every other bibr model gets there. On the
    CPU the session is opened first and SaT is built around it. A CUDA session, and
    a stand-in for ``SaT`` in a test, take the class's own constructor.
    """
    from bibr.utils.onnx_providers import create_session, selected_device

    _install_fast_token_to_char_probs()
    target_dir = Path(sat_target)
    onnx_path = target_dir / "model_optimized.onnx"
    cfg_path = target_dir / "config.json"
    is_real_sat = isinstance(sat_cls, type) and getattr(sat_cls, "__module__", "").startswith(
        "wtpsplit_lite"
    )
    device = selected_device(providers)
    if not (onnx_path.is_file() and cfg_path.is_file()) or (device == "cuda" and not is_real_sat):
        with local_cuda(device):
            return sat_cls(sat_target, **model_kwargs)
    if device == "cuda":
        import onnxruntime as ort

        ort_kwargs = model_kwargs.get("ort_kwargs") or {}
        with local_cuda():
            session = ort.InferenceSession(str(onnx_path), providers=providers, **ort_kwargs)
        return _wrap_sat_custom_session(
            sat_cls, sat_target, target_dir, model_kwargs, providers, session
        )

    # Native Apple Silicon MLX Metal GPU / optional OpenVINO CPU backends for
    # wtpsplit-sat come first, then ONNX Runtime. Skipped when ``sat_cls`` is a
    # test mock.
    if is_real_sat and len(providers) == 1 and providers[0] == "CPUExecutionProvider":
        if allow_mlx:
            from bibr.utils.mlx_sat import (
                create_mlx_sat_session,
                mlx_sat_mode,
                should_try_mlx_sat,
            )

            if should_try_mlx_sat(onnx_path):
                try:
                    mlx_session = create_mlx_sat_session(onnx_path, model_name="wtpsplit-sat")
                    if mlx_session is not None:
                        return _wrap_sat_custom_session(
                            sat_cls,
                            sat_target,
                            target_dir,
                            model_kwargs,
                            providers,
                            mlx_session,
                        )
                except Exception as exc:  # noqa: BLE001 — auto mode falls back cleanly
                    if mlx_sat_mode() == "on":
                        raise
                    logger.warning(
                        "MLX Metal load failed for wtpsplit-sat (%s); falling back to CPU",
                        exc,
                    )

        from bibr.utils.openvino_runtime import (
            create_openvino_session,
            openvino_backend_mode,
            should_use_openvino_cpu,
        )

        if should_use_openvino_cpu(onnx_path, model_name="wtpsplit-sat"):
            try:
                ov_session = create_openvino_session(onnx_path, model_name="wtpsplit-sat")
                return _wrap_sat_custom_session(
                    sat_cls,
                    sat_target,
                    target_dir,
                    model_kwargs,
                    providers,
                    ov_session,
                )
            except Exception as exc:  # noqa: BLE001 — auto mode falls back to ORT
                if openvino_backend_mode() == "openvino":
                    raise
                logger.warning(
                    "OpenVINO CPU load failed for wtpsplit-sat (%s); falling back to ONNX Runtime",
                    exc,
                )

        from bibr.utils.onnx_providers import available_cpu_count

        # SaT runs short batch=1 paragraphs in parallel on CPU; 2 intra-op
        # threads on >=8-CPU hosts cuts threadpool overhead (-17-20% CPU) while
        # keeping single-paragraph latency fast (ML_ONNX_THREADS still overrides).
        sat_intra_threads = 2 if available_cpu_count() >= 8 else None
        session, _device = create_session(
            onnx_path,
            device="cpu",
            model_name="wtpsplit-sat",
            disable_cpu_arena=True,
            allow_openvino=False,
            allow_mlx=False,
            cpu_intra_threads=sat_intra_threads,
        )
        return _wrap_sat_custom_session(
            sat_cls, sat_target, target_dir, model_kwargs, providers, session
        )

    return sat_cls(sat_target, **model_kwargs)


class BaseSentenceSegmenter:
    """wtpsplit-lite SaT wrapper: loading, warmup, and the sync split core.

    Subclasses set ``_variant`` (used in device reporting), may extend
    ``__init__`` to add their concurrency state, and implement their own
    async ``segment_batch``.
    """

    _variant = "base"
    _threshold: float | None
    _block_size: int | None
    _eval_stride: int | None

    def __init__(
        self,
        model_name: str | None = None,
        use_gpu: bool | None = None,
        threshold: float | None = None,
        settings: GlobalSettings | None = None,
    ):
        from wtpsplit_lite import SaT

        from bibr.utils.device import report_device
        from bibr.utils.onnx_providers import (
            cpu_ort_session_options,
            cuda_ort_session_options,
            cuda_provider_available,
            get_ort_providers,
            is_session_gpu_oom,
            selected_device,
            session_device,
            shrink_arena_after_runs,
            warn_session_on_cpu,
        )

        self._settings = settings if settings is not None else snapshot_settings()
        self._resolved_model = resolve_wtpsplit_model(
            model_name or self._settings.WTPSPLIT_MODEL,
            revision=self._settings.WTPSPLIT_MODEL_REVISION,
        )
        self._model_name = self._resolved_model.model_name
        if threshold is not None:
            self._threshold = _validate_threshold(threshold, source="constructor")
            self._threshold_source = "constructor"
        elif self._settings.WTPSPLIT_THRESHOLD is not None:
            self._threshold = _validate_threshold(
                self._settings.WTPSPLIT_THRESHOLD,
                source="WTPSPLIT_THRESHOLD",
            )
            self._threshold_source = "WTPSPLIT_THRESHOLD"
        elif self._resolved_model.manifest_threshold is not None:
            self._threshold = self._resolved_model.manifest_threshold
            self._threshold_source = _SEGMENTER_MANIFEST
        elif self._resolved_model.default_threshold is not None:
            self._threshold = self._resolved_model.default_threshold
            self._threshold_source = "pinned model default"
        else:
            self._threshold = None
            self._threshold_source = "wtpsplit default"
        setting_block_size = self._settings.WTPSPLIT_BLOCK_SIZE
        setting_stride = self._settings.WTPSPLIT_STRIDE
        if (setting_block_size is None) != (setting_stride is None):
            raise ValueError("Wtpsplit block size and stride must be configured together")
        if setting_block_size is not None and setting_stride is not None:
            if setting_stride > setting_block_size:
                raise ValueError("Wtpsplit stride cannot exceed block size")
            self._block_size = setting_block_size
            self._eval_stride = setting_stride
            self._windowing_source = "WTPSPLIT_BLOCK_SIZE/WTPSPLIT_STRIDE"
        elif self._resolved_model.manifest_block_size is not None:
            self._block_size = self._resolved_model.manifest_block_size
            self._eval_stride = self._resolved_model.manifest_eval_stride
            self._windowing_source = _SEGMENTER_MANIFEST
        elif self._resolved_model.default_block_size is not None:
            self._block_size = self._resolved_model.default_block_size
            self._eval_stride = self._resolved_model.default_eval_stride
            self._windowing_source = "pinned model default"
        else:
            self._block_size = None
            self._eval_stride = None
            self._windowing_source = "wtpsplit default"

        # Auto-detect: use the GPU when onnxruntime exposes the CUDA EP, unless
        # explicitly disabled (use_gpu=False) for VRAM-constrained deployments.
        if use_gpu is None:
            use_gpu = cuda_provider_available()

        mem_limit = (
            self._settings.SEGMENTER_GPU_MEM_LIMIT_MB * 1024 * 1024
            if self._settings.SEGMENTER_GPU_MEM_LIMIT_MB > 0 and use_gpu
            else None
        )
        providers = get_ort_providers(
            enable_cuda=use_gpu,
            model_name="wtpsplit-sat",
            gpu_mem_limit=mem_limit,
        )
        model_kwargs: dict[str, Any] = {"ort_providers": providers, "hub_prefix": None}
        use_shared_cuda_arena = False
        if selected_device(providers) != "cuda":
            # CPU-only SaT session: skip ORT's CPU arena (audit-measured
            # ~2.8 GB after one paper).
            cpu_options = cpu_ort_session_options()
            if cpu_options is not None:
                model_kwargs["ort_kwargs"] = {"sess_options": cpu_options}
        else:
            cuda_options, use_shared_cuda_arena = cuda_ort_session_options(gpu_mem_limit=mem_limit)
            if cuda_options is not None:
                model_kwargs["ort_kwargs"] = {"sess_options": cuda_options}
        sat_target = self._model_name
        tokenizer = self._resolved_model.tokenizer_name_or_path
        if not self._resolved_model.is_local:
            # Hub model: load its snapshot as a directory, never by Hub id
            # (see materialize_hub_snapshot for why).
            sat_target, tokenizer = materialize_hub_snapshot(
                self._resolved_model.repo_id, self._resolved_model.revision
            )
        model_kwargs["tokenizer_name_or_path"] = tokenizer or base_tokenizer_dir()
        self.model = None
        try:
            self.model = _open_sat_with_cache(SaT, sat_target, model_kwargs, providers)
        except Exception as exc:
            # On a nearly full card the CUDA session cannot even be opened
            # (its arena cannot place the weights): use the CPU, as a single
            # text that does not fit at run time does, rather than failing
            # every paper of the chunk with parse_failed.
            if not is_session_gpu_oom(exc, providers):
                raise
            warn_session_on_cpu("SentenceSegmenter (wtpsplit-sat)", exc)
        if self.model is None:
            providers = get_ort_providers(
                enable_cuda=False, enable_coreml=False, model_name="wtpsplit-sat (CPU)"
            )
            model_kwargs["ort_providers"] = providers
            model_kwargs.pop("ort_kwargs", None)
            cpu_options = cpu_ort_session_options()
            if cpu_options is not None:
                model_kwargs["ort_kwargs"] = {"sess_options": cpu_options}
            self.model = _open_sat_with_cache(
                SaT, sat_target, model_kwargs, providers, allow_mlx=False
            )
        # SaT opens the ORT session itself. Report the providers that session
        # got, not the ones requested: ORT drops a CUDA provider that fails to
        # start and runs on CPU.
        session = self.model.model.ort_session
        device = session_device(session, providers, model_name="wtpsplit-sat")
        if device == "cpu" and selected_device(providers) == "cuda":
            # ORT silently dropped CUDA and kept the CUDA SessionOptions (CPU
            # arena on = ~2.8 GB, 2 host threads, no exact-INT8). Reopen cleanly
            # on CPU so SaT uses its tuned CPU options and cached CPU graph.
            self.model = None
            session = None
            providers = get_ort_providers(
                enable_cuda=False, enable_coreml=False, model_name="wtpsplit-sat (CPU)"
            )
            model_kwargs["ort_providers"] = providers
            model_kwargs.pop("ort_kwargs", None)
            cpu_options = cpu_ort_session_options()
            if cpu_options is not None:
                model_kwargs["ort_kwargs"] = {"sess_options": cpu_options}
            self.model = _open_sat_with_cache(
                SaT, sat_target, model_kwargs, providers, allow_mlx=False
            )
            session = self.model.model.ort_session
            device = "cpu"
        # What a CPU copy needs, opened only when one text does not fit on a
        # nearly full GPU (see ``_split_batch_with_retry``).
        self._device = device
        # How texts are grouped into calls depends on the provider the session
        # really runs on (see ``_sub_batch_size``).
        self._cpu_session = _runs_on_cpu_provider(session)
        self._sat_target = sat_target
        self._sat_tokenizer = model_kwargs["tokenizer_name_or_path"]
        self._cpu_model: SaT | None = None
        self._cpu_model_lock = threading.Lock()
        # SaT also runs the session itself, so wrap it in place: on CUDA, each
        # run (or periodic interval under the shared env arena) frees unused blocks.
        self.model.model.ort_session = shrink_arena_after_runs(
            session,
            gpu_mem_limit=mem_limit,
            shared_cuda_arena=use_shared_cuda_arena and device == "cuda",
        )
        logger.info(
            "SentenceSegmenter ready (source=%s, threshold=%s, threshold_source=%s, "
            "windowing=%s/%s, windowing_source=%s, manifest_revision=%s, providers=%s)",
            self._resolved_model.source,
            self._threshold if self._threshold is not None else "default",
            self._threshold_source,
            self._block_size if self._block_size is not None else "default",
            self._eval_stride if self._eval_stride is not None else "default",
            self._windowing_source,
            self._resolved_model.manifest_revision or "none",
            session.get_providers(),
        )
        report_device(f"SentenceSegmenter ({self._variant})", device, gpu_capable=True)
        if not (self._variant == "local" and getattr(self, "_cpu_session", False)):
            self._run_warmup()

    def _run_warmup(self):
        """Run warmup inference to initialize ONNX session and JIT caches."""
        if self.model is None:
            return
        try:
            with local_cuda(self._device):
                self.model.split(
                    ["This is a warmup sentence. It has two parts."], **self._split_kwargs()
                )
            logger.info("SentenceSegmenter warmup complete")
        except Exception as e:
            raise_if_gpu_lost()
            logger.warning("SentenceSegmenter warmup failed: %s", e)

    def _sub_batch_size(self) -> int:
        """Texts per wtpsplit call on the session this segmenter runs on."""
        if getattr(self, "_cpu_session", False):
            return self._settings.SEGMENTER_CPU_SUB_BATCH_SIZE
        ort_sess = getattr(getattr(self.model, "model", None), "ort_session", None)
        if (
            ort_sess is not None
            and hasattr(ort_sess, "get_providers")
            and "MLXExecutionProvider" in (ort_sess.get_providers() or ())
        ):
            # On unified-memory Apple Silicon, sub-batch 16 gives peak Metal throughput
            # (4.36x vs ORT CPU) while avoiding the +118 MB padding surge of bs=32.
            return min(self._settings.SEGMENTER_SUB_BATCH_SIZE, 16)
        return self._settings.SEGMENTER_SUB_BATCH_SIZE

    def _split_many(self, texts: list[str]) -> list[list[str]]:
        """Split each text into sentences.

        wtpsplit pads every text of a call to the longest one in it, so how
        the texts are grouped into calls decides how much of the model's work
        is padding.

        On a CPU session each text gets its own call
        (SEGMENTER_CPU_SUB_BATCH_SIZE, 1 by default). Nothing is padded, and on
        a CPU that is worth more than the calls it adds. A text's sentences
        then also depend on that text alone, not on the texts it arrived with.

        On CUDA the texts go in groups of SEGMENTER_SUB_BATCH_SIZE, which also
        bounds the memory of one call (large papers, or concurrent requests
        sharing the GPU). They are batched shortest first and the results put
        back in input order, so a group holds texts of similar length; in
        document order a single long paragraph made its 31 neighbours run at
        its length. In a group a break's score moves a little with the batch
        (about 0.002), so a break right at the threshold can flip.
        """
        if not texts:
            return []

        results: list[list[str]] = [[] for _ in texts]
        ort_session = getattr(getattr(self.model, "model", None), "ort_session", None)
        use_fast_path = ort_session is not None and (
            self._threshold is None or self._threshold >= 0.15
        )
        if use_fast_path:
            pending_indices: list[int] = []
            for idx, txt in enumerate(texts):
                if _is_trivial_single_sentence(txt):
                    results[idx] = [txt] if txt else []
                else:
                    pending_indices.append(idx)
            if not pending_indices:
                return results
        else:
            pending_indices = list(range(len(texts)))

        sub_batch = self._sub_batch_size()
        if len(pending_indices) > sub_batch:
            logger.debug("Sub-batching %d texts into groups of %d", len(pending_indices), sub_batch)

        # Stable sort on character length (a cheap stand-in for token count).
        order = sorted(
            pending_indices,
            key=lambda i: len(texts[i]) if isinstance(texts[i], str | bytes) else 0,
        )
        groups = [order[start : start + sub_batch] for start in range(0, len(order), sub_batch)]
        if getattr(self, "_cpu_session", False) and ort_session is not None and len(groups) > 1:
            from bibr.utils.onnx_providers import (
                _onnx_thread_settings,
                available_cpu_count,
                cpu_data_parallel_workers,
                run_cpu_dp_bounded,
            )

            req_threads, _spin = _onnx_thread_settings()
            sat_intra: int | None = (
                req_threads if req_threads > 0 else (2 if available_cpu_count() >= 8 else None)
            )
            workers = min(len(groups), cpu_data_parallel_workers(sat_intra, cap=8))
            ov_req = getattr(ort_session, "_optimal_requests", None)
            if isinstance(ov_req, int) and ov_req > 0:
                workers = min(workers, ov_req)
            if workers > 1:

                def _run_group(positions: list[int]) -> list[list[str]]:
                    return self._split_batch_with_retry([texts[i] for i in positions])

                # Longest-processing-time-first (LPT) over a sliding window avoids
                # wave barriers and starts the longest paragraphs first so workers
                # finish together instead of trailing behind one long tail block.
                lpt_groups = list(reversed(groups))
                group_outputs = run_cpu_dp_bounded(lpt_groups, _run_group, workers=workers)
                for positions, split in zip(lpt_groups, group_outputs, strict=True):
                    for position, sentences in zip(positions, split, strict=True):
                        results[position] = sentences
                return results

        for positions in groups:
            split = self._split_batch_with_retry([texts[i] for i in positions])
            for position, sentences in zip(positions, split, strict=True):
                results[position] = sentences

        return results

    def _split_batch_with_retry(self, texts: list[str]) -> list[list[str]]:
        """Run model.split() with automatic batch halving on GPU OOM.

        A single text that still does not fit is split by a CPU copy of the
        model when the session is on the GPU: on a nearly full card the
        halving reached one 3,361-character text within 40 ms and the paper
        failed with ``parse_failed``. A CPU session halves on its own arena
        failures as before, and its single text raises.
        """
        from bibr.utils.gpu_oom import is_memory_error

        on_gpu = getattr(self, "_device", "cpu") == "cuda"
        try:
            return self._collect_split_result(texts)
        except Exception as exc:
            if not is_memory_error(exc, on_gpu=on_gpu):
                raise
            if len(texts) == 1 and not on_gpu:
                logger.error(
                    "OOM on single text (%d chars), cannot reduce batch further", len(texts[0])
                )
                raise

        # Retried outside the handler, so the failed run's traceback is freed.
        if len(texts) == 1:
            logger.warning("OOM on single text (%d chars); splitting it on the CPU", len(texts[0]))
            return self._collect_split_result(texts, model=self._cpu_sat())

        half = max(1, len(texts) // 2)
        logger.warning(
            "OOM with batch size %d, retrying as %d + %d",
            len(texts),
            half,
            len(texts) - half,
        )
        left = self._split_batch_with_retry(texts[:half])
        right = self._split_batch_with_retry(texts[half:])
        return left + right

    def _cpu_sat(self):
        """A CPU copy of the SaT model, built on first use (GPU OOM last resort)."""
        with self._cpu_model_lock:
            if self._cpu_model is None:
                from wtpsplit_lite import SaT

                from bibr.utils.onnx_providers import cpu_ort_session_options, get_ort_providers

                cpu_providers = get_ort_providers(
                    enable_cuda=False, enable_coreml=False, model_name="wtpsplit-sat (CPU)"
                )
                model_kwargs: dict[str, Any] = {
                    "ort_providers": cpu_providers,
                    "hub_prefix": None,
                    "tokenizer_name_or_path": self._sat_tokenizer,
                }
                cpu_options = cpu_ort_session_options()
                if cpu_options is not None:
                    model_kwargs["ort_kwargs"] = {"sess_options": cpu_options}
                self._cpu_model = _open_sat_with_cache(
                    SaT, self._sat_target, model_kwargs, cpu_providers, allow_mlx=False
                )
                logger.info("SentenceSegmenter CPU copy ready for GPU out-of-memory retries")
            return self._cpu_model

    def _collect_split_result(self, batch: list[str], *, model=None) -> list[list[str]]:
        """Call model.split() and normalize the result to list[list[str]].

        ``model`` defaults to the loaded SaT (the CPU copy after a GPU OOM). It misses
        sentence ends of Chinese and Japanese, so its sentences are cut once more behind
        the clear full stops of these scripts.
        """
        assert self.model is not None  # noqa: S101 — segment_batch ensures load
        batch = [_coerce_split_text(text) for text in batch]
        try:
            split = self._collect_model_split_result(batch, model=model)
        except TypeError as exc:
            if not _is_tokenizer_textencode_error(exc):
                raise
            split = self._collect_split_result_with_tokenizer_fallback(batch, exc, model=model)
        return [cut_behind_wide_stops(sentences) for sentences in split]

    def _collect_model_split_result(self, batch: list[str], *, model=None) -> list[list[str]]:
        """Call wtpsplit and normalize its generator/list return shape."""
        assert self.model is not None  # noqa: S101 — segment_batch ensures load
        split_result = (model or self.model).split(batch, **self._split_kwargs())
        if hasattr(split_result, "__next__"):
            return list(split_result)
        if len(batch) == 1 and split_result and not isinstance(split_result[0], list):
            return [split_result]
        return list(split_result)

    def _split_kwargs(self) -> dict[str, float | int]:
        kwargs: dict[str, float | int] = {}
        if self._threshold is not None:
            kwargs["threshold"] = self._threshold
        block_size = getattr(self, "_block_size", None)
        eval_stride = getattr(self, "_eval_stride", None)
        if block_size is not None and eval_stride is not None:
            kwargs["block_size"] = block_size
            kwargs["stride"] = eval_stride
        return kwargs

    def _collect_split_result_with_tokenizer_fallback(
        self, batch: list[str], exc: TypeError, *, model=None
    ) -> list[list[str]]:
        """Isolate wtpsplit tokenizer failures to one paragraph when possible."""
        if len(batch) == 1:
            text = batch[0]
            logger.warning(
                "SentenceSegmenter tokenizer rejected one text (%d chars); "
                "using punctuation fallback: %s",
                len(text),
                exc,
            )
            return [_fallback_split_text(text)]

        half = max(1, len(batch) // 2)
        left = self._collect_split_result(batch[:half], model=model)
        right = self._collect_split_result(batch[half:], model=model)
        return left + right

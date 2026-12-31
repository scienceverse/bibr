"""Runtime selection for bibr's local models: ONNX Runtime first, torch as fallback.

Every model that bibr serves locally (layout detector, section and paper
classifiers, NER reference parser) has two implementations with the same
interface — an ONNX Runtime class (core install) and the original torch class
(``torch`` extra). This module owns the one rule that picks between them,
driven by ``ML_RUNTIME``:

- ``auto`` (default): the ONNX bundle when it resolves, else torch when it is
  importable, else a :class:`~bibr.exceptions.ConfigurationError` that names
  the extra and the setting that points at a bundle.
- ``onnx``: the bundle must resolve.
- ``torch``: torch must be importable.

An ONNX bundle is an ``onnx/`` directory holding ``bibr_onnx.json`` (the
manifest), ``model.onnx`` and, for text models, ``tokenizer.json``. It lives
either next to the torch artifacts in the model's Hub repo at the pinned
revision, or in a local directory named by the model setting.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from bibr.exceptions import ConfigurationError
from bibr.utils.ml_extra import torch_extra_hint
from bibr.utils.transient import is_transient_network_error

logger = logging.getLogger(__name__)

Runtime = Literal["onnx", "torch"]

ONNX_DIRNAME = "onnx"
ONNX_MANIFEST = "bibr_onnx.json"
ONNX_MODEL = "model.onnx"
MANIFEST_SCHEMA_VERSION = 1

# ``name`` or ``org/name`` with each part starting with a word character, so
# absolute, ``./``, ``../`` and ``~`` paths never match.
_HUB_REPO_ID = re.compile(r"(?:\w[\w.-]*/)?\w[\w.-]*", re.ASCII)


def torch_available() -> bool:
    """True when torch is installed (checked without importing it)."""
    return importlib.util.find_spec("torch") is not None


def read_onnx_manifest(bundle_dir: str | Path) -> dict[str, Any]:
    """Load and sanity-check ``bibr_onnx.json`` from a bundle directory."""
    bundle_dir = Path(bundle_dir)
    path = bundle_dir / ONNX_MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"ONNX bundle manifest {path} is unreadable: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ConfigurationError(f"ONNX bundle manifest {path} must contain a JSON object")
    version = manifest.get("schema_version")
    if version != MANIFEST_SCHEMA_VERSION:
        raise ConfigurationError(
            f"ONNX bundle manifest {path} has schema_version {version!r}; this bibr "
            f"understands {MANIFEST_SCHEMA_VERSION}"
        )
    model_file = bundle_dir / manifest.get("model_file", ONNX_MODEL)
    if not model_file.is_file():
        raise ConfigurationError(f"ONNX bundle {bundle_dir} is missing {model_file.name}")
    return manifest


def is_hub_repo_id(
    repo_id: str, *, bare_name: bool = False, filename: str | None = None, warn: bool = True
) -> bool:
    """Whether ``repo_id`` is shaped like a Hugging Face Hub repo id.

    ``org/name`` always; a bare ``name`` only with ``bare_name`` (the
    segmenter's short names). Such an id is fetched from the Hub at its pinned
    revision and never looked up relative to the working directory, where a
    ``./org/name`` directory would otherwise replace the model. A local copy
    is loaded by writing it as a path: ``./org/name``, absolute, or ``~/...``.
    When one exists, a warning names the path to write; ``filename``, from an
    ``org/name:filename`` spec, completes it, and ``warn=False`` leaves the
    warning to the resolver called next.
    """
    if not _HUB_REPO_ID.fullmatch(repo_id) or ("/" not in repo_id and not bare_name):
        return False
    if warn and Path(repo_id).exists():
        logger.warning(
            "%s is read as a Hugging Face Hub id, not as the local path of the same "
            "name in the working directory; write ./%s to load the local copy",
            repo_id,
            f"{repo_id}/{filename}" if filename else repo_id,
        )
    return True


def local_onnx_bundle(path: str | Path) -> Path | None:
    """The ONNX bundle a local model path names, or ``None``.

    For a directory: its ``onnx/`` subdirectory, else the directory itself when
    it holds the bundle (a directory named ``onnx`` is always read as the
    bundle). For a file: the sibling ``onnx/`` directory.
    """
    path = Path(path).expanduser()
    if path.is_dir():
        candidates = (path,) if path.name == ONNX_DIRNAME else (path / ONNX_DIRNAME, path)
    elif path.is_file():
        candidates = (path.parent / ONNX_DIRNAME,)
    else:
        return None
    return next(
        (b for b in candidates if (b / ONNX_MODEL).is_file() and (b / ONNX_MANIFEST).is_file()),
        None,
    )


def find_onnx_bundle(
    model_id: str | None,
    revision: str | None = None,
    *,
    label: str = "model",
    raise_transient: bool = False,
) -> Path | None:
    """Locate the ``onnx/`` bundle for ``model_id``, or ``None``.

    ``model_id`` may be a Hub repo id — optionally ``org/repo:filename`` —
    resolved at ``revision``, or a local directory (the bundle is
    ``<dir>/onnx``, or the directory itself when it holds one) or file (a
    sibling ``onnx/`` directory, for ``NER_PARSER_CKPT`` style checkpoint
    paths); see :func:`local_onnx_bundle` and :func:`is_hub_repo_id`.
    Hub lookups download the manifest first and then every file it lists, so
    a fully cached bundle resolves offline; a repo, revision or file that does
    not exist, or an unreachable Hub with nothing cached, yields ``None``
    (logged at INFO — this is the normal state until the artifacts are
    published). With ``raise_transient`` a network failure (see
    :func:`~bibr.utils.transient.is_transient_network_error`) is raised
    instead, for a caller that retries later and must not read a blip as "no
    bundle"; a bundle that is confirmed missing still yields ``None``.
    """
    if not model_id:
        return None
    repo_id, _, filename = str(model_id).partition(":")
    if not is_hub_repo_id(repo_id, filename=filename):
        return local_onnx_bundle(str(model_id))

    from bibr.utils.hf_cache import hf_download_or_cached

    try:
        manifest_path = Path(
            hf_download_or_cached(repo_id, f"{ONNX_DIRNAME}/{ONNX_MANIFEST}", revision)
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files") or [ONNX_MODEL]
        for name in files:
            hf_download_or_cached(repo_id, f"{ONNX_DIRNAME}/{name}", revision)
    except Exception as exc:  # noqa: BLE001 — absence is the expected outcome
        if raise_transient and is_transient_network_error(exc):
            raise
        from bibr.utils.hf_cache import hub_offline

        reason = str(exc).splitlines()[0][:200] if str(exc) else ""
        if hub_offline():
            # Not "no bundle published": the files are not in this machine's
            # cache and nothing may be fetched. The caller's torch fallback
            # would otherwise report its own, unrelated error.
            logger.warning(
                "The ONNX bundle of the %s (%s@%s) is not complete in the Hub cache and "
                "HF_HUB_OFFLINE is set, so it cannot be downloaded: %s: %s. Run once "
                "online, or fetch that revision into the cache.",
                label,
                repo_id,
                revision or "main",
                type(exc).__name__,
                reason,
            )
            return None
        logger.info(
            "No ONNX bundle for %s (%s@%s): %s: %s",
            label,
            repo_id,
            revision or "main",
            type(exc).__name__,
            reason,
        )
        return None
    return manifest_path.parent


def resolve_runtime(
    label: str,
    *,
    settings,
    bundle: Callable[[], Path | None],
    bundle_hint: str,
) -> tuple[Literal["onnx"], Path] | tuple[Literal["torch"], None]:
    """Apply the ``ML_RUNTIME`` rule for one model.

    ``bundle`` is called at most once (only when ONNX is a candidate) and
    returns the bundle directory or ``None``. ``bundle_hint`` completes the
    sentence "… or <hint>" in the error raised when neither runtime is usable.
    """
    mode = getattr(getattr(settings, "ml", None), "runtime", "auto")
    if mode == "torch":
        if torch_available():
            return "torch", None
        raise ConfigurationError(
            f"{label}: ML_RUNTIME=torch but torch is not installed. Install it with "
            f"{torch_extra_hint()}, or set ML_RUNTIME=auto to use an ONNX bundle."
        )

    bundle_dir = bundle()
    if bundle_dir is not None:
        return "onnx", bundle_dir
    if mode == "onnx":
        raise ConfigurationError(
            f"{label}: ML_RUNTIME=onnx but no ONNX bundle was found; {bundle_hint}."
        )
    if torch_available():
        return "torch", None
    raise ConfigurationError(
        f"{label}: no ONNX bundle was found and torch is not installed. Either install the "
        f"torch extra ({torch_extra_hint()}) or {bundle_hint}."
    )


def hub_bundle_hint(setting: str, model_id: str | None, revision: str | None) -> str:
    """Standard ``bundle_hint`` wording for a Hub-hosted model."""
    where = f"{model_id}@{revision or 'main'}" if model_id else "the configured repo"
    return (
        f"publish an onnx/ bundle to {where} or point {setting} at a local directory, "
        "written as a path (./dir, /abs/dir or ~/dir), containing onnx/model.onnx and "
        "onnx/bibr_onnx.json"
    )

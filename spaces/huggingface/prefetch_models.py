"""Put the model files ``bibr --standard`` loads into the Hugging Face cache.

``README.md`` lists the same files under ``preload_from_hub``, so Hugging Face
downloads them while it builds the Space's image and a restart downloads
nothing. :func:`prefetch_standard_models` still runs at every start: it finds
those files in the cache, and downloads what the installed bibr pins that the
image does not hold (a release that moved a model pin, a Space built without
the preload list).

``python prefetch_models.py --print-preload`` prints the ``preload_from_hub``
block for the installed bibr, from the files this script has just cached.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import snapshot_download

from bibr.config import GlobalSettings
from bibr.ocr.table_tsr import TSR_MODEL_FILE
from bibr.segmenter_base import (
    base_tokenizer_dir,
    materialize_hub_snapshot,
    resolve_wtpsplit_model,
)

#: ``(repo_id, revision, allow_patterns)``; no patterns means every file of the repo.
ModelFiles = tuple[str, str | None, tuple[str, ...] | None]

# A bibr ONNX bundle keeps what the runtime opens under onnx/; the PyTorch
# weights beside it (0.6 GB and 1.2 GB for the two classifiers) are never read.
_ONNX_BUNDLE = ("onnx/*",)


def standard_model_files(settings: GlobalSettings | None = None) -> list[ModelFiles]:
    """The pinned files of every model a Standard run can load, largest repos first."""
    settings = settings or GlobalSettings()
    ml, ocr = settings.ml, settings.ocr
    specs: list[ModelFiles] = [
        (ml.section_classifier_model_id, ml.section_classifier_revision, _ONNX_BUNDLE),
        (ml.paper_classifier_model_id, ml.paper_classifier_revision, _ONNX_BUNDLE),
        (settings.NER_PARSER_CKPT, settings.NER_PARSER_REVISION, _ONNX_BUNDLE),
        (settings.REF_TEXT_SEG_MODEL_ID, settings.REF_TEXT_SEG_REVISION, _ONNX_BUNDLE),
        (ml.front_tagger_model_id, ml.front_tagger_revision, _ONNX_BUNDLE),
        (ml.statement_tagger_model_id, ml.statement_tagger_revision, _ONNX_BUNDLE),
        (settings.layout.onnx_model_id, settings.layout.onnx_revision, _ONNX_BUNDLE),
        # Only the three files formula_mfr.py actually opens (encoder, decoder, tokenizer).
        (
            ocr.formula_specialist_model_id,
            ocr.formula_specialist_revision,
            ("encoder_model.onnx", "decoder_model_merged.onnx", "tokenizer.json"),
        ),
        # One of several versions of the table model in this repo.
        (ocr.table_specialist_model_id, ocr.table_specialist_revision, (TSR_MODEL_FILE,)),
        (ml.front_role_model_id, ml.front_role_revision, ("front_role.json", "front_role.npz")),
        (
            settings.REF_GEOM_TAGGER_MODEL_ID,
            settings.REF_GEOM_TAGGER_REVISION,
            ("gate.json", "onnx/*"),
        ),
        (settings.REF_GEOM_SEG_MODEL_ID, settings.REF_GEOM_SEG_REVISION, None),
    ]
    return [spec for spec in specs if spec[0]]


def _repo_of_snapshot(snapshot: str) -> str:
    """The repository of a cache snapshot directory (``models--org--name/snapshots/<commit>``)."""
    _kind, _, repo = Path(snapshot).parent.parent.name.partition("--")
    return repo.replace("--", "/", 1)


def _download(spec: ModelFiles) -> str:
    repo_id, revision, allow_patterns = spec
    kwargs: dict[str, object] = {}
    if revision:
        kwargs["revision"] = revision
    if allow_patterns:
        kwargs["allow_patterns"] = list(allow_patterns)
    return snapshot_download(repo_id, **kwargs)


def prefetch_standard_models(*, max_workers: int = 4) -> dict[str, str]:
    """Cache every file a Standard run loads; ``{repo_id: snapshot directory}``.

    Uses ``huggingface_hub`` only: nothing here imports ONNX Runtime or CUDA,
    which a ZeroGPU Space must not touch before ``@spaces.GPU`` forks.
    """
    settings = GlobalSettings()
    specs = standard_model_files(settings)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        snapshots = dict(zip((spec[0] for spec in specs), pool.map(_download, specs), strict=True))

    # The sentence segmenter and the tokenizer it borrows go through bibr's own
    # loaders, which open them by path: what they cache is what a run finds.
    resolved = resolve_wtpsplit_model(settings.WTPSPLIT_MODEL)
    if not resolved.is_local:
        model_dir, _tokenizer_dir = materialize_hub_snapshot(resolved.repo_id, resolved.revision)
        snapshots[resolved.repo_id] = model_dir
        tokenizer_dir = base_tokenizer_dir()
        snapshots[_repo_of_snapshot(tokenizer_dir)] = tokenizer_dir
    print(
        f"Standard models ready: {len(snapshots)} repositories in "
        f"{time.perf_counter() - started:.1f}s",
        flush=True,
    )
    return snapshots


# Hugging Face refuses a Space whose ``preload_from_hub`` has more entries.
PRELOAD_LIMIT = 10


def preload_from_hub_lines(snapshots: dict[str, str], *, limit: int = PRELOAD_LIMIT) -> list[str]:
    """``README.md``'s ``preload_from_hub`` entries for cached ``snapshots``.

    One ``"<repo> <file>,<file> <commit>"`` per repository, naming the files
    this script cached at the commit bibr pins. Only the ``limit`` largest
    repositories are listed; the Space downloads the others when it starts.
    """
    entries = []
    for repo_id, snapshot_dir in snapshots.items():
        snapshot = Path(snapshot_dir)
        paths = [
            path for path in snapshot.rglob("*") if path.is_file() and not path.name.startswith(".")
        ]
        files = sorted(path.relative_to(snapshot).as_posix() for path in paths)
        size = sum(path.stat().st_size for path in paths)
        entries.append((size, f"{repo_id} {','.join(files)} {snapshot.name}"))
    entries.sort(key=lambda entry: entry[0], reverse=True)
    return [line for _size, line in entries[:limit]]


if __name__ == "__main__":
    cached = prefetch_standard_models()
    if "--print-preload" in sys.argv[1:]:
        print("preload_from_hub:")
        for line in preload_from_hub_lines(cached):
            print(f"  - {line}")

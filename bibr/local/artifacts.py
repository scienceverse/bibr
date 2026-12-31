"""Local durable artifact writer used by explicit CLI file outputs."""

from __future__ import annotations

import errno
import json
import os
import re
import uuid
from pathlib import Path

from bibr.pipeline.artifacts import (
    ArtifactDisposition,
    EnrichmentSidecar,
    RunState,
    canonical_json_sha256,
)

_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def escape_json_surrogates(text: str) -> str:
    """Escape lone UTF-16 surrogates (e.g. Linux ``surrogateescape`` filenames)
    inside serialized JSON text so it is always valid UTF-8 and round-trips
    losslessly through :func:`json.loads`.
    """
    return _LONE_SURROGATE_RE.sub(lambda m: f"\\u{ord(m.group(0)):04x}", text)


def chew_export_of(path: Path) -> Path | None:
    """The export ``bibr chew -o`` wrote *path* beside as one of its sidecars,
    or None when *path* is not such a sidecar."""
    name = path.name
    for suffix, ext in (
        (".json.receipt.json", ".json"),
        (".json.enrichment.json", ".json"),
        (".bibr.receipt.json", ".bibr"),
        (".bibr.enrichment.json", ".bibr"),
    ):
        if name.endswith(suffix):
            return path.with_name(name[: -len(suffix)] + ext)
    # x.core.json / x.core.bibr is the pre-enrichment checkpoint of x.json / x.bibr
    # and repeats its paper_id. The receipt beside the export distinguishes it from
    # a paper genuinely named x.core.
    for core_suffix, ext in ((".core.json", ".json"), (".core.bibr", ".bibr")):
        if name.endswith(core_suffix):
            export = path.with_name(name[: -len(core_suffix)] + ext)
            if export.is_file() and export.with_name(export.name + ".receipt.json").is_file():
                return export
    return None


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EINVAL, errno.ENOTSUP, errno.EPERM}:
            return
        raise
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in {errno.EBADF, errno.EINVAL, errno.ENOTSUP, errno.EPERM}:
                raise
    finally:
        os.close(fd)


def atomic_write_json(path: Path, payload: object, *, fsync: bool = True, **json_kwargs) -> None:
    """Atomically replace *path* with flushed, optionally fsynced UTF-8 JSON.

    When no pretty-printing or custom stdlib JSON options are requested,
    uses :func:`bibr.utils.json_fast.dumps_bytes` (compact UTF-8 bytes,
    ~10× faster than ``json.dump`` while still rejecting ``NaN``/``Infinity``).
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fast_keys = {"separators", "ensure_ascii", "allow_nan"}
    use_fast = (
        set(json_kwargs).issubset(fast_keys)
        and json_kwargs.get("ensure_ascii", False) is False
        and json_kwargs.get("allow_nan", False) is False
        and json_kwargs.get("separators", (",", ":")) == (",", ":")
    )
    encoded: bytes | None = None
    if use_fast:
        from bibr.utils.json_fast import dumps_bytes

        # Encode before creating the temp file so non-serializable / NaN payloads
        # never leave an open descriptor or orphan temp file (especially on Windows).
        try:
            encoded = dumps_bytes(payload)
        except (UnicodeEncodeError, TypeError) as exc:
            if isinstance(exc, TypeError) and "surrogate" not in str(exc).lower():
                raise
            encoded = None
    # A short random name: one derived from the destination's would exceed
    # NAME_MAX (255 bytes) for long, legal destination names. Created with the
    # process umask applied, as any file the user writes is: ``mkstemp`` makes
    # owner-only files, which left exports unreadable to a shared group.
    temp_path = destination.parent / f".bibr-{uuid.uuid4().hex[:12]}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(temp_path, flags, 0o666)
    fd_owned = True
    try:
        if encoded is not None:
            fd_owned = False
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                if fsync:
                    os.fsync(handle.fileno())
        else:
            options = {"ensure_ascii": False, "allow_nan": False, **json_kwargs}
            serialized = escape_json_surrogates(json.dumps(payload, **options))
            fd_owned = False
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                if fsync:
                    os.fsync(handle.fileno())
        os.replace(temp_path, destination)
        if fsync:
            _fsync_directory(destination.parent)
    except BaseException:
        if fd_owned:
            os.close(fd)
        temp_path.unlink(missing_ok=True)
        raise


class LocalArtifactSink:
    """Artifact sink rooted at one caller-requested result filename."""

    def __init__(
        self,
        destination: Path,
        *,
        json_kwargs: dict | None = None,
        archive_profile: str = "full",
        archive_compression_level: int = 19,
        archive_drop_table_html: bool = False,
    ) -> None:
        self.requested_path = Path(destination)
        self._json_kwargs = dict(json_kwargs or {})
        self._is_archive = self.requested_path.suffix.lower() == ".bibr"
        self._archive_profile = archive_profile
        self._archive_compression_level = archive_compression_level
        self._archive_drop_table_html = archive_drop_table_html
        self._attempts: list[dict] = []
        self._events: list[dict[str, str]] | None = None

    def destination_path(self, fs) -> Path:
        disposition = fs.artifact_disposition or ArtifactDisposition.PROMOTABLE
        if disposition == ArtifactDisposition.PROMOTABLE:
            return self.requested_path
        return (
            self.requested_path.parent / "_quarantine" / str(disposition) / self.requested_path.name
        )

    def sidecar_path(self, fs) -> Path:
        destination = self.destination_path(fs)
        return destination.with_name(f"{destination.name}.enrichment.json")

    def core_path(self, fs) -> Path:
        destination = self.destination_path(fs)
        if destination.suffix:
            return destination.with_suffix(f".core{destination.suffix}")
        return destination.with_name(f"{destination.name}.core.json")

    def receipt_path(self, fs) -> Path:
        # Stable across disposition resolution: STARTED is recorded before
        # Validate, while quarantine placement is not known until post-parse.
        return self.requested_path.with_name(f"{self.requested_path.name}.receipt.json")

    def write_core(self, fs, payload: dict) -> str:
        # The sibling core remains immutable when the public destination is
        # later materialized with a verified enrichment sidecar. Always written
        # lossless (profile="full") so enrichment replay verifies against the
        # exact pre-enrichment canonical JSON digest.
        if self._is_archive:
            from bibr.export.archive import write_archive

            write_archive(
                [payload],
                self.core_path(fs),
                profile="full",
                compression_level=self._archive_compression_level,
                validate=False,
            )
            return canonical_json_sha256(payload)
        atomic_write_json(self.core_path(fs), payload, **self._json_kwargs)
        return canonical_json_sha256(payload)

    def materialize(self, fs, payload: dict) -> None:
        """Atomically publish an already verified payload to its routed destination."""
        if self._is_archive:
            from bibr.export.archive import write_archive

            write_archive(
                [payload],
                self.destination_path(fs),
                profile=self._archive_profile,  # type: ignore[arg-type]
                compression_level=self._archive_compression_level,
                drop_table_html=self._archive_drop_table_html,
                validate=False,
            )
            return
        atomic_write_json(self.destination_path(fs), payload, **self._json_kwargs)

    def read_core(self, fs) -> dict:
        core = self.core_path(fs)
        if self._is_archive or core.suffix.lower() == ".bibr":
            from bibr.export.archive import read_archive

            return read_archive(core, verify=True)
        with core.open(encoding="utf-8") as handle:
            value = json.load(handle)
        if not isinstance(value, dict):
            raise ValueError("core checkpoint must be a JSON object")
        return value

    def write_enrichment(self, fs, sidecar: EnrichmentSidecar) -> None:
        atomic_write_json(self.sidecar_path(fs), sidecar.to_dict(), **self._json_kwargs)

    def read_enrichment(self, fs) -> EnrichmentSidecar:
        with self.sidecar_path(fs).open(encoding="utf-8") as handle:
            value = json.load(handle)
        if not isinstance(value, dict):
            raise ValueError("enrichment sidecar must be a JSON object")
        return EnrichmentSidecar.from_dict(value)

    def _load_attempt_history(self, fs) -> None:
        if self._events is not None:
            return
        receipt_path = self.receipt_path(fs)
        existing: dict = {}
        try:
            with receipt_path.open(encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                existing = loaded
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass
        attempts = existing.get("attempts")
        if isinstance(attempts, list):
            self._attempts = list(attempts)
        elif isinstance(existing.get("events"), list) and existing["events"]:
            self._attempts = [
                {
                    "attempt_id": existing.get("attempt_id", "legacy"),
                    "events": list(existing["events"]),
                }
            ]
        self._events = []
        self._attempts.append({"attempt_id": uuid.uuid4().hex, "events": self._events})

    @staticmethod
    def _terminal(events: list[dict[str, str]]) -> bool:
        if not events:
            return False
        last = events[-1]
        return last["state"] == str(RunState.ENRICHMENT_COMPLETE) or (
            last["state"] == str(RunState.CORE_WRITTEN)
            and last.get("detail") == "enrichment_not_requested"
        )

    @staticmethod
    def _accept_transition(events: list[dict[str, str]], state: RunState) -> bool:
        if not events:
            return True
        previous = events[-1]["state"]
        if previous in {
            str(RunState.ENRICHMENT_COMPLETE),
            str(RunState.FAILED),
            str(RunState.CUTOFF_INTERRUPTED),
        }:
            return False
        if (
            previous == str(RunState.CORE_WRITTEN)
            and events[-1].get("detail") == "enrichment_not_requested"
        ):
            return False
        if previous == str(state):
            return False
        rank = {
            str(RunState.STARTED): 0,
            str(RunState.CORE_WRITTEN): 1,
            str(RunState.ENRICHMENT_PARTIAL): 2,
            str(RunState.ENRICHMENT_COMPLETE): 3,
            str(RunState.FAILED): 3,
            str(RunState.CUTOFF_INTERRUPTED): 3,
        }
        return rank[str(state)] >= rank.get(previous, -1)

    def record(self, fs, state: RunState, *, detail: str | None = None) -> None:
        self._load_attempt_history(fs)
        assert self._events is not None
        event = {"state": str(state)}
        if detail:
            event["detail"] = " ".join(str(detail).split())[:512]
        # Receipts are a monotonic state log. Repeated callbacks are harmless,
        # and a completed attempt cannot be regressed by late cancellation.
        if self._accept_transition(self._events, state):
            self._events.append(event)
        disposition = fs.artifact_disposition or ArtifactDisposition.PROMOTABLE
        terminal = self._terminal(self._events)
        retryable = disposition != ArtifactDisposition.PROMOTABLE or not terminal
        receipt = {
            "schema_version": "1",
            "source_path": str(fs.path),
            "destination_path": str(self.destination_path(fs)),
            # Decided when the result is written. A paper that failed before has none.
            "disposition": str(disposition) if fs.artifact_disposition else None,
            "core_sha256": fs.core_sha256,
            "retryable": retryable,
            "events": list(self._events),
            "attempts": self._attempts,
        }
        atomic_write_json(self.receipt_path(fs), receipt, **self._json_kwargs)

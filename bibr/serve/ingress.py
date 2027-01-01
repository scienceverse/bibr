"""Private, disk-backed handoff of uploads to the inference worker."""

from __future__ import annotations

import asyncio
import errno
import gzip
import hashlib
import hmac
import logging
import os
import re
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from starlette.datastructures import UploadFile
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from bibr.serve.admission import UploadAdmission, route_path
from bibr.utils.text import strip_lone_surrogates

logger = logging.getLogger(__name__)

PUBLIC_EXTRACT_PATH = "/papers/extract"
_CHUNK_SIZE = 1024 * 1024
_STALE_SWEEP_MAX_INTERVAL_SECONDS = 30.0
#: How long a request body may pause before the request is answered 408. An
#: upload holds one of the PIPELINE_MAX_ACTIVE_UPLOADS places while it arrives,
#: so clients that stopped sending would otherwise block every other upload.
BODY_STALL_SECONDS = 60.0
#: Maximum total time a request body may take to arrive, even when bytes keep
#: trickling in below ``BODY_STALL_SECONDS`` per chunk. Prevents a slow-drip
#: client from holding an upload admission slot indefinitely.
BODY_TOTAL_TIMEOUT_SECONDS = 600.0
#: The bulk job routes parse their body on the event loop. Their 500 job ids
#: are 18 KB, so these bodies get a limit of their own below the upload limit.
_BULK_JOB_PATHS = frozenset({"/papers/jobs/status", "/papers/jobs/results"})
_BULK_JOB_BODY_MAX_BYTES = 1024 * 1024
#: The gzip level for responses: level 3 is ~2.5x faster than level 6 on JSON
#: text (and ~6x faster than Starlette's default 9) with virtually identical
#: compressed size.
GZIP_COMPRESSLEVEL = 3
#: Bodies from this size are gzipped (the app's GZipMiddleware minimum_size).
GZIP_MIN_BYTES = 1000
FORM_OPTION_MAX_BYTES = 64
_FORM_OPTION_NAMES = (
    "start_page",
    "end_page",
    "include_figures",
    "include_regions",
    "include_region_meta",
    "include_diagnostics",
    "crossref",
    "consolidate",
    "refs",
    "ref_seg",
    "mode",
)
#: Root keys that may be requested via ``?tables=...`` projection (the envelope
#: keys ``paper_id``, ``schema_version``, and ``source`` are always included).
_PROJECTABLE_ROOT_KEYS = frozenset(
    {
        "metadata",
        "author",
        "affiliation",
        "funding",
        "text",
        "section",
        "url",
        "bib",
        "bib_author",
        "xref",
        "figure",
        "table",
        "footnote",
        "supplement",
        "subject",
        "contributor",
        "review",
        "review_text",
        "equation",
        "stat",
        "metadata_match",
        "affiliation_match",
        "funding_match",
        "bib_match",
        "extraction",
    }
)
_ENVELOPE_ROOT_KEYS = ("paper_id", "schema_version", "source")
PARQUET_MEDIA_TYPE = "application/vnd.apache.parquet"
ARCHIVE_MEDIA_TYPE = "application/vnd.bibr.archive+zip"
SERVE_ARCHIVE_COMPRESSION_LEVEL = 6
_SAFE_ARCHIVE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")
_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
# "*/*; q=.2" without the zero is what Java's HttpURLConnection sends by itself.
_QVALUE_RE = re.compile(r"^(?:0(?:\.[0-9]{0,3})?|\.[0-9]{1,3}|1(?:\.0{0,3})?)$")
_SUPPORTED_RESPONSE_MEDIA_TYPES: tuple[tuple[str, str, int], ...] = (
    ("json", "application/json", 3),
    ("bibr", ARCHIVE_MEDIA_TYPE, 2),
    ("parquet", PARQUET_MEDIA_TYPE, 1),
)
#: Text parts one request may carry. Unknown names are ignored but still
#: counted by the parser, so they get an allowance of their own on top of the
#: options: every option plus a few names this server does not know (a newer
#: client's options) must still fit.
_MAX_FORM_FIELDS = len(_FORM_OPTION_NAMES) + 16
_VALID_REF_PARSE = frozenset({"ner", "llm", "llm-chunked", "ref-llm", "off"})
_VALID_REF_SEG = frozenset({"geom", "region", "llm", "crf"})
_VALID_MODE = frozenset({"standard", "xl", "auto"})

MULTIPART_OPENAPI_EXTRA = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "additionalProperties": False,
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "companion_pdf": {
                            "type": "string",
                            "format": "binary",
                            "description": "Optional PDF of the same article for JATS or BITS XML. Both files share the upload limit.",
                        },
                        "start_page": {"type": "string"},
                        "end_page": {"type": "string"},
                        "include_figures": {"type": "string"},
                        "include_regions": {"type": "string"},
                        "include_region_meta": {
                            "type": "string",
                            "description": (
                                "Boolean (true/false, 1/0, yes/no): emit "
                                "extraction.text_regions, each text row's page, box "
                                "(PDF points from the top-left), font and region type. "
                                "Off by default; it adds about a fifth to the output."
                            ),
                        },
                        "include_diagnostics": {
                            "type": "string",
                            "description": (
                                "Boolean (true/false, 1/0, yes/no): emit verbose per-candidate "
                                "stage receipts (citation_linking, caption_assignment, "
                                "reference_yield, identity.receipt). Off by default."
                            ),
                        },
                        "crossref": {
                            "type": "string",
                            "description": (
                                "Boolean (true/false, 1/0, yes/no): run Crossref/resolver "
                                "reference enrichment for this request. Omit to follow the "
                                "server's CROSSREF_ENRICH setting (off by default)."
                            ),
                        },
                        "consolidate": {"type": "string"},
                        "refs": {"type": "string"},
                        "ref_seg": {"type": "string"},
                        "mode": {
                            "type": "string",
                            "enum": ["standard", "xl", "auto"],
                            "description": (
                                "Run mode for this request: standard makes no LLM call (local "
                                "models only), xl uses the server's LLM and is refused (400) "
                                "when the server has none. Omit or auto to follow the server's "
                                "PIPELINE_MODE (default: standard). Legacy aliases lite, fast "
                                "and full are also accepted."
                            ),
                        },
                    },
                }
            }
        },
    }
}

DispatchCallable = Callable[[dict[str, object]], Awaitable[Any]]


class UploadTooLargeError(ValueError):
    pass


class EmptyUploadError(ValueError):
    pass


class UploadStorageError(OSError):
    pass


class UploadIntegrityError(RuntimeError):
    pass


class InvalidMultipartError(ValueError):
    pass


class InvalidUploadOptionError(ValueError):
    pass


def configure_multipart_spooling(spool_memory_bytes: int) -> int:
    """Set Starlette's multipart spool bound to bibr's upload spool setting."""
    from starlette.formparsers import MultiPartParser

    threshold = max(1, spool_memory_bytes)
    MultiPartParser.spool_max_size = threshold
    return threshold


@dataclass(frozen=True)
class StoredUpload:
    upload_id: str
    filename: str
    size: int
    sha256_hex: str
    companion_upload_id: str | None = None
    companion_filename: str | None = None
    companion_size: int | None = None
    companion_sha256_hex: str | None = None

    def to_descriptor(self, fields: Mapping[str, object]) -> dict[str, object]:
        desc: dict[str, object] = {
            "upload_id": self.upload_id,
            "filename": self.filename,
            "size": self.size,
            "sha256": self.sha256_hex,
            **{key: value for key, value in fields.items() if value is not None},
        }
        if self.companion_upload_id is not None:
            desc["companion_upload_id"] = self.companion_upload_id
            desc["companion_filename"] = self.companion_filename or "companion.pdf"
            desc["companion_size"] = self.companion_size
            desc["companion_sha256"] = self.companion_sha256_hex
        return desc


def _write_and_hash(handle: Any, digest: Any, chunk: bytes) -> None:
    """Hash and write one upload chunk off the event loop in a single worker hop."""
    digest.update(chunk)
    handle.write(chunk)


@dataclass
class UploadStore:
    root: Path
    max_size: int
    spool_memory_bytes: int
    stale_after_seconds: int
    _leased_uploads: set[str] = field(default_factory=set, init=False, repr=False)
    _lease_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _last_sweep_mono: float = field(default=float("-inf"), init=False, repr=False)

    @classmethod
    def create(
        cls,
        *,
        max_size: int,
        spool_memory_bytes: int,
        stale_after_seconds: int,
    ) -> UploadStore:
        root = Path(tempfile.mkdtemp(prefix="bibr-serve-upload-"))
        root.chmod(0o700)
        return cls(
            root=root,
            max_size=max_size,
            spool_memory_bytes=max(1, spool_memory_bytes),
            stale_after_seconds=stale_after_seconds,
        )

    async def persist(self, upload: UploadFile) -> StoredUpload:
        await asyncio.to_thread(self._ensure_root)
        interval = min(_STALE_SWEEP_MAX_INTERVAL_SECONDS, max(0.0, float(self.stale_after_seconds)))
        now_mono = time.monotonic()
        if interval <= 0.0 or (now_mono - self._last_sweep_mono) >= interval:
            self._last_sweep_mono = now_mono
            await asyncio.to_thread(self.sweep_stale)
        filename = bounded_upload_filename(upload.filename)

        upload_id = uuid.uuid4().hex
        path = self.root / upload_id
        digest = hashlib.sha256()
        size = 0
        self._lease(upload_id)
        try:
            handle = await asyncio.to_thread(path.open, "xb")
            try:
                while chunk := await upload.read(_CHUNK_SIZE):
                    size += len(chunk)
                    if size > self.max_size:
                        raise UploadTooLargeError(f"upload exceeds {self.max_size} bytes")
                    await asyncio.to_thread(_write_and_hash, handle, digest, chunk)
                if size == 0:
                    raise EmptyUploadError("empty upload")
            finally:
                await asyncio.to_thread(handle.close)
        except OSError as exc:
            await asyncio.to_thread(self._remove_canonical_id, upload_id)
            if _is_storage_quota_error(exc):
                raise UploadStorageError("insufficient temporary storage") from None
            raise
        except BaseException:
            await asyncio.to_thread(self._remove_canonical_id, upload_id)
            raise

        return StoredUpload(
            upload_id=upload_id,
            filename=filename,
            size=size,
            sha256_hex=digest.hexdigest(),
        )

    async def remove(self, upload_id: str) -> None:
        await asyncio.to_thread(self._remove_canonical_id, upload_id)

    async def close(self) -> None:
        await asyncio.to_thread(self.close_sync)

    @staticmethod
    def _is_owned_dir(info: os.stat_result) -> bool:
        is_ours = not hasattr(os, "geteuid") or info.st_uid == os.geteuid()
        return stat.S_ISDIR(info.st_mode) and is_ours

    def _owned_root_info(self, *, action: str) -> os.stat_result | None:
        """Return ``lstat`` info when ``self.root`` is our directory, else ``None``."""
        try:
            info = self.root.lstat()
        except FileNotFoundError:
            return None
        if not self._is_owned_dir(info):
            logger.warning(
                "Refusing to %s upload folder %s: it was replaced by something else",
                action,
                self.root,
            )
            return None
        return info

    @contextmanager
    def _open_owned_root(self, *, action: str):
        """Yield ``(ok, dir_fd, info)`` after verifying ``self.root`` is our real directory.

        Uses ``O_DIRECTORY | O_NOFOLLOW`` + ``fstat`` on POSIX so a symlink or
        directory swap cannot trick sweep/close/cleanup into unlinking outside
        ``self.root``.
        """
        info = self._owned_root_info(action=action)
        if info is None:
            yield False, None, None
            return
        if (
            hasattr(os, "O_DIRECTORY")
            and hasattr(os, "O_NOFOLLOW")
            and os.listdir in os.supports_fd
            and os.stat in os.supports_dir_fd
            and os.unlink in os.supports_dir_fd
        ):
            try:
                dir_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            except FileNotFoundError:
                yield False, None, None
                return
            except OSError:
                logger.warning(
                    "Refusing to %s upload folder %s: it was replaced by something else",
                    action,
                    self.root,
                )
                yield False, None, None
                return
            try:
                fd_info = os.fstat(dir_fd)
                if not (self._is_owned_dir(fd_info) and os.path.samestat(info, fd_info)):
                    logger.warning(
                        "Refusing to %s upload folder %s: it was replaced by something else",
                        action,
                        self.root,
                    )
                    yield False, None, None
                    return
                yield True, dir_fd, fd_info
            finally:
                os.close(dir_fd)
        else:
            yield True, None, info

    def _ensure_root(self) -> None:
        """Make the folder again when a clean-up of the temporary directory removed it.

        Its name is known by then, so a folder that somebody else put in its place
        is refused: uploads can be confidential.
        """
        with self._lease_lock:
            if self._closed:
                raise RuntimeError("upload store is closed")
            try:
                self.root.mkdir(mode=0o700)
            except FileExistsError:
                info = self.root.lstat()
                if not self._is_owned_dir(info):
                    raise RuntimeError(
                        f"the upload folder {self.root} was replaced by something else"
                    ) from None
                return
            logger.warning("The upload folder %s was removed; made it again", self.root)

    def sweep_stale(self, now: float | None = None) -> None:
        current_time = time.time() if now is None else now
        with self._open_owned_root(action="sweep") as (ok, dir_fd, _root_info):
            if not ok:
                return
            if dir_fd is not None:
                for name in os.listdir(dir_fd):
                    try:
                        if self._is_leased(name):
                            continue
                        age = (
                            current_time
                            - os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mtime
                        )
                        if age > self.stale_after_seconds:
                            _remove_owned_entry_at(dir_fd, name)
                    except FileNotFoundError:
                        continue
            else:
                try:
                    entries = tuple(self.root.iterdir())
                except FileNotFoundError:
                    return
                for entry in entries:
                    try:
                        if self._is_leased(entry.name):
                            continue
                        age = current_time - entry.stat(follow_symlinks=False).st_mtime
                        if age > self.stale_after_seconds:
                            _remove_owned_entry(entry)
                    except FileNotFoundError:
                        continue

    def _lease(self, upload_id: str) -> None:
        with self._lease_lock:
            if self._closed:
                raise RuntimeError("upload store is closed")
            self._leased_uploads.add(upload_id)

    def _is_leased(self, upload_id: str) -> bool:
        with self._lease_lock:
            return upload_id in self._leased_uploads

    def _remove_canonical_id(self, upload_id: object) -> None:
        canonical_id = _canonical_upload_id(upload_id)
        if canonical_id is None:
            return
        try:
            with self._open_owned_root(action="clean") as (ok, dir_fd, _root_info):
                if not ok:
                    return
                if dir_fd is not None:
                    _remove_owned_entry_at(dir_fd, canonical_id)
                else:
                    _remove_owned_entry(self.root / canonical_id)
        finally:
            with self._lease_lock:
                self._leased_uploads.discard(canonical_id)

    def close_sync(self) -> None:
        """Synchronously close the owned root, including during failed construction."""
        with self._lease_lock:
            if self._closed:
                return
            self._closed = True
            self._leased_uploads.clear()
        self._close_owned_root()

    def _close_owned_root(self) -> None:
        with self._open_owned_root(action="close") as (ok, dir_fd, root_info):
            if not ok:
                return
            if dir_fd is not None:
                for name in os.listdir(dir_fd):
                    try:
                        mode = os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(mode) or stat.S_ISLNK(mode):
                        _remove_owned_entry_at(dir_fd, name)
            else:
                try:
                    entries = tuple(self.root.iterdir())
                except FileNotFoundError:
                    return
                for entry in entries:
                    try:
                        mode = entry.lstat().st_mode
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(mode) or stat.S_ISLNK(mode):
                        _remove_owned_entry(entry)
        cur_info = self._owned_root_info(action="remove")
        if cur_info is None or root_info is None or not os.path.samestat(root_info, cur_info):
            return
        try:
            self.root.rmdir()
        except FileNotFoundError:
            return


def _is_storage_quota_error(exc: OSError) -> bool:
    quota_errors = {errno.ENOSPC}
    if hasattr(errno, "EDQUOT"):
        quota_errors.add(errno.EDQUOT)
    return exc.errno in quota_errors


def bounded_upload_filename(filename: object) -> str:
    """Return the only caller filename representation allowed into descriptors.

    A lone surrogate (half an emoji) has no UTF-8 form, so no JSON answer and no
    Redis record could carry the name; it is replaced with U+FFFD.
    """
    bounded = strip_lone_surrogates(str(filename or "")[:255])
    if not bounded:
        raise EmptyUploadError("empty filename")
    return bounded


def _validate_upload_options(values: Mapping[str, str]) -> dict[str, str]:
    # FastAPI's prior Form(None) dependency normalized an empty optional text
    # part to None. Preserve that public behavior under explicit parsing.
    bounded = {name: value for name, value in values.items() if value != ""}
    for name, raw_value in bounded.items():
        if len(raw_value.encode("utf-8", "surrogatepass")) > FORM_OPTION_MAX_BYTES:
            raise InvalidUploadOptionError(f"{name} exceeds the {FORM_OPTION_MAX_BYTES}-byte limit")

    def _optional_int(name: str) -> int | None:
        value = bounded.get(name)
        if value in (None, ""):
            return None
        try:
            parsed = int(value)
        except ValueError:
            raise InvalidUploadOptionError(f"{name} must be an integer") from None
        if parsed < 0:
            raise InvalidUploadOptionError(f"{name} must be >= 0")
        return parsed

    start_page = _optional_int("start_page")
    end_page = _optional_int("end_page")
    if start_page is not None and end_page is not None and start_page > end_page:
        raise InvalidUploadOptionError(
            f"start_page ({start_page}) must be <= end_page ({end_page})"
        )

    for name in (
        "include_figures",
        "include_regions",
        "include_region_meta",
        "include_diagnostics",
        "crossref",
    ):
        value = bounded.get(name)
        if value is None:
            continue
        if value.lower() not in ("true", "false", "1", "0", "yes", "no"):
            raise InvalidUploadOptionError(f"{name} must be a boolean (true/false, 1/0, yes/no)")

    choices = {
        "consolidate": frozenset({"fill", "replace"}),
        "refs": _VALID_REF_PARSE,
        "ref_seg": _VALID_REF_SEG,
        "mode": _VALID_MODE,
    }
    for name, valid in choices.items():
        value = bounded.get(name)
        if value is None:
            continue
        normalized = value.lower()
        if name == "mode":
            from bibr.run_mode import normalize_mode

            norm_mode = normalize_mode(normalized) or normalized
            if norm_mode != normalized:
                normalized = norm_mode
                bounded["mode"] = norm_mode
        if normalized not in valid:
            if name == "consolidate":
                detail = "consolidate must be 'fill' or 'replace'"
            else:
                detail = f"{name} must be one of: " + ", ".join(sorted(valid - {""}))
            raise InvalidUploadOptionError(detail)

    _check_mode(bounded)

    return bounded


def _check_mode(options: Mapping[str, str]) -> None:
    """Refuse a request whose mode cannot run on this server, before anything is stored.

    ``mode=xl`` needs an LLM, and a standard request (its own ``mode=standard``, or the
    server's mode when it names none) cannot also ask for an LLM reference parser
    or segmenter. Both would otherwise be a failed or quietly downgraded run.
    """
    from bibr.config import Settings
    from bibr.run_mode import LLM_PARSE_STRATEGIES, llm_configured, normalize_mode, resolve_mode

    requested = normalize_mode(options.get("mode", "")) or ""
    if requested == "xl" and not llm_configured(Settings, backend="cloud"):
        raise InvalidUploadOptionError(
            "mode=xl needs an LLM and this server has none configured; "
            "use mode=standard, or leave mode out to follow the server"
        )
    llm_options = [
        f"{name}={options[name]}"
        for name, llm_values in (("refs", LLM_PARSE_STRATEGIES), ("ref_seg", {"llm"}))
        if options.get(name, "").lower() in llm_values
    ]
    if (
        llm_options
        and requested != "xl"
        and (requested == "standard" or resolve_mode(Settings, backend="cloud") == "standard")
    ):
        raise InvalidUploadOptionError(
            f"{', '.join(llm_options)} calls an LLM, which standard mode never does; "
            "send mode=xl, or drop the option"
        )


@asynccontextmanager
async def parse_multipart_request(request: Request, *, allow_companion_pdf: bool = False):
    """Yield bounded upload/options (plus optional companion PDF when enabled) and release spools."""
    from python_multipart.exceptions import MultipartParseError
    from starlette.formparsers import MultiPartException, MultiPartParser

    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "multipart/form-data":
        raise InvalidMultipartError("Invalid multipart body")

    parser = MultiPartParser(
        request.headers,
        request.stream(),
        max_files=2 if allow_companion_pdf else 1,
        max_fields=_MAX_FORM_FIELDS,
        max_part_size=FORM_OPTION_MAX_BYTES,
    )
    form = None
    try:
        try:
            try:
                form = await parser.parse()
            except (MultiPartException, MultipartParseError, UnicodeError):
                # UnicodeError: the client's charset cannot decode a field.
                raise InvalidMultipartError("Invalid multipart body") from None

            upload: UploadFile | None = None
            companion_pdf: UploadFile | None = None
            raw_options: dict[str, str] = {}
            for name, value in form.multi_items():
                if isinstance(value, UploadFile):
                    if name == "file" and upload is None:
                        upload = value
                        continue
                    if allow_companion_pdf and name == "companion_pdf" and companion_pdf is None:
                        companion_pdf = value
                        continue
                    raise InvalidMultipartError("Unexpected multipart file")
                if name not in _FORM_OPTION_NAMES:
                    # FastAPI's prior Form(None) dependency dropped unrecognized
                    # text fields, and clients may depend on that (the Platform
                    # worker sent include_region_meta long before this route
                    # accepted it). Ignore them — max_fields and max_part_size
                    # still bound what an unknown name can cost us.
                    continue
                if name in raw_options:
                    raise InvalidMultipartError("Duplicate multipart field")
                if not isinstance(value, str):
                    raise InvalidMultipartError("Invalid multipart field")
                raw_options[name] = value

            if upload is None:
                raise EmptyUploadError("empty filename")
            if companion_pdf is not None:
                from bibr.input.supported_files import file_extension_of, is_jats_extension

                primary_name = upload.filename or ""
                comp_name = companion_pdf.filename or ""
                if not (
                    is_jats_extension(primary_name) or file_extension_of(primary_name) == ".zip"
                ):
                    raise InvalidMultipartError(
                        "companion_pdf can only be paired with a JATS XML input"
                    )
                if file_extension_of(comp_name) != ".pdf":
                    raise InvalidMultipartError("companion_pdf must have a .pdf filename")
                if b"%PDF-" not in await companion_pdf.read(1024):
                    raise InvalidMultipartError("companion_pdf must contain a PDF")
                await companion_pdf.seek(0)
            options = _validate_upload_options(raw_options)
            if allow_companion_pdf:
                yield upload, companion_pdf, options
            else:
                yield upload, options
        finally:
            try:
                if form is not None:
                    await form.close()
            finally:
                # Starlette 1.3.1 can return FormData after finalizing a
                # truncated part without adding its UploadFile to that form.
                # Close every still-open parser-owned spool on every exit.
                for spool in getattr(parser, "_files_to_close_on_error", ()):
                    if not spool.closed:
                        spool.close()
    except OSError as exc:
        if _is_storage_quota_error(exc):
            raise UploadStorageError("insufficient temporary storage") from None
        raise


async def persist_upload_pair(
    store: UploadStore,
    upload: UploadFile,
    companion_pdf: UploadFile | None = None,
) -> StoredUpload:
    """Persist primary upload and optional companion PDF under combined size bounds."""
    stored = await store.persist(upload)
    if companion_pdf is None:
        return stored
    comp_stored: StoredUpload | None = None
    try:
        comp_stored = await store.persist(companion_pdf)
        if stored.size + comp_stored.size > store.max_size:
            raise UploadTooLargeError("Combined upload exceeds max file size")
    except BaseException:
        await store.remove(stored.upload_id)
        if comp_stored is not None:
            await store.remove(comp_stored.upload_id)
        raise
    return StoredUpload(
        upload_id=stored.upload_id,
        filename=stored.filename,
        size=stored.size,
        sha256_hex=stored.sha256_hex,
        companion_upload_id=comp_stored.upload_id,
        companion_filename=comp_stored.filename,
        companion_size=comp_stored.size,
        companion_sha256_hex=comp_stored.sha256_hex,
    )


async def persist_multipart_request(
    request: Request,
    store: UploadStore,
) -> tuple[StoredUpload, dict[str, str]]:
    """Parse and persist one upload (plus optional companion PDF), closing spools before return."""
    from bibr.serve.admission import release_spool_slot

    stored: StoredUpload | None = None
    try:
        async with parse_multipart_request(request, allow_companion_pdf=True) as (
            upload,
            companion_pdf,
            options,
        ):
            stored = await persist_upload_pair(store, upload, companion_pdf)
        # The body is on disk and Starlette's spool is closed, so this request
        # no longer occupies the resource the admission gate bounds. Hand the
        # slot back before the pipeline runs, or a saturated pipeline would
        # keep rejecting uploads the server has capacity to accept.
        release_spool_slot(request)
        return stored, options
    except BaseException:
        if stored is not None:
            await store.remove(stored.upload_id)
            if stored.companion_upload_id is not None:
                await store.remove(stored.companion_upload_id)
        raise


class BodySizeLimit:
    """Refuse a request whose body grows past ``max_size`` bytes with a 413.

    Counted as the body arrives, so a body sent without a ``Content-Length``
    (chunked) is capped too. The 413 is raised from the route's body read and
    rendered by FastAPI as ``{"detail": "Payload too large"}``. A body that stops
    arriving for ``BODY_STALL_SECONDS``, or does not finish arriving within
    ``BODY_TOTAL_TIMEOUT_SECONDS``, is answered 408 the same way, and the
    connection is closed.
    """

    def __init__(
        self,
        app,
        *,
        max_size: int | None = None,
        stall_seconds: float | None = None,
        total_timeout_seconds: float | None = None,
    ) -> None:
        self.app = app
        self.max_size = max_size
        self.stall_seconds = stall_seconds
        self.total_timeout_seconds = total_timeout_seconds

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or self.max_size is None:
            await self.app(scope, receive, send)
            return
        from fastapi import HTTPException

        max_size = self.max_size
        if route_path(scope) in _BULK_JOB_PATHS:
            max_size = min(max_size, _BULK_JOB_BODY_MAX_BYTES)
        # Fast-reject declared oversized requests before FastAPI/Starlette
        # begins spooling bytes to disk; streaming checks below still enforce
        # the cap on chunked or lying Content-Length bodies.
        for header_name, header_val in scope.get("headers", ()):
            if header_name.lower() == b"content-length":
                try:
                    declared = int(header_val.decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    break
                if declared > max_size:
                    body = b'{"detail":"Payload too large"}'
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 413,
                            "headers": [
                                (b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode("ascii")),
                            ],
                        }
                    )
                    await send({"type": "http.response.body", "body": body})
                    return
                break
        total = 0
        complete = False
        stall_seconds = BODY_STALL_SECONDS if self.stall_seconds is None else self.stall_seconds
        total_timeout_seconds = (
            BODY_TOTAL_TIMEOUT_SECONDS
            if self.total_timeout_seconds is None
            else self.total_timeout_seconds
        )
        deadline: float | None = None

        async def limited_receive():
            nonlocal total, complete, deadline
            if complete:  # e.g. a route that waits for the client to hang up
                return await receive()
            now = time.monotonic()
            if deadline is None:
                deadline = now + total_timeout_seconds
            remaining = deadline - now
            if remaining <= 0:
                raise HTTPException(
                    408,
                    f"Request body did not finish arriving within {total_timeout_seconds:g} seconds",
                    headers={"Connection": "close"},
                )
            wait_limit = min(stall_seconds, remaining)
            try:
                async with asyncio.timeout(wait_limit):
                    message = await receive()
            except TimeoutError:
                if time.monotonic() >= deadline:
                    detail = (
                        "Request body did not finish arriving within "
                        f"{total_timeout_seconds:g} seconds"
                    )
                else:
                    detail = f"No part of the request body arrived for {stall_seconds:g} seconds"
                raise HTTPException(
                    408,
                    detail,
                    headers={"Connection": "close"},
                ) from None
            complete = not message.get("more_body", False)
            total += len(message.get("body", b""))
            if total > max_size:
                raise HTTPException(413, "Payload too large")
            if not complete and time.monotonic() >= deadline:
                raise HTTPException(
                    408,
                    f"Request body did not finish arriving within {total_timeout_seconds:g} seconds",
                    headers={"Connection": "close"},
                )
            return message

        await self.app(scope, limited_receive, send)


class InferenceDispatchTracker:
    """Own inference tasks and their persisted uploads across waiter cancellation."""

    def __init__(
        self,
        *,
        dispatch: DispatchCallable,
        store: UploadStore,
        worker_restarting: Callable[[], bool] | None = None,
    ) -> None:
        self._dispatch = dispatch
        self._store = store
        self._worker_restarting = worker_restarting
        self._tasks: set[asyncio.Task[Any]] = set()
        self._owned_uploads: dict[asyncio.Task[Any], tuple[str | None, str | None]] = {}
        self._closed = False

    @property
    def restarting(self) -> bool:
        """The worker died and its replacement is not ready yet: what can wait should."""
        return self._worker_restarting is not None and self._worker_restarting()

    @property
    def outstanding(self) -> int:
        return sum(not task.done() for task in self._tasks)

    async def _remove_upload(self, upload_id: str | None) -> None:
        if upload_id is not None:
            await self._store.remove(upload_id)

    async def submit(
        self,
        descriptor: dict[str, object],
        request_state=None,
        *,
        admission: UploadAdmission | None = None,
    ) -> Any:
        # Dispatch may mutate its descriptor. Always release both uploads.
        upload_id = _canonical_upload_id(descriptor.get("upload_id"))
        companion_upload_id = _canonical_upload_id(descriptor.get("companion_upload_id"))
        if self._closed:
            await self._remove_upload(upload_id)
            await self._remove_upload(companion_upload_id)
            raise RuntimeError("inference dispatch tracker is closed")

        async def _run() -> Any:
            try:
                return await self._dispatch(descriptor)
            finally:
                await self._remove_upload(upload_id)
                await self._remove_upload(companion_upload_id)

        task = asyncio.create_task(_run(), name="bibr-inference-dispatch")
        self._tasks.add(task)
        self._owned_uploads[task] = (upload_id, companion_upload_id)
        release_inflight = admission.detach_inflight() if admission is not None else None

        def _release_ownership(done_task: asyncio.Task[Any]) -> None:
            self._tasks.discard(done_task)
            self._owned_uploads.pop(done_task, None)
            if release_inflight is not None:
                release_inflight()
            if not done_task.cancelled():
                # Consume any exception so early client disconnects do not log
                # "Task exception was never retrieved".
                done_task.exception()

        task.add_done_callback(_release_ownership)
        if request_state is not None:
            request_state.inference_outstanding = self.outstanding
        return await asyncio.shield(task)

    async def submit_raw(
        self,
        descriptor: dict[str, object],
        request_state=None,
        *,
        admission: UploadAdmission | None = None,
    ) -> Any:
        """Like :meth:`submit`, requesting zero-copy ``PreEncodedJson`` from the worker."""
        return await self.submit(
            {**descriptor, "_raw_json": True},
            request_state,
            admission=admission,
        )

    async def discard(self, descriptor: Mapping[str, object]) -> None:
        """Remove an upload descriptor (and any companion PDF) that will never be dispatched."""
        await self._remove_upload(_canonical_upload_id(descriptor.get("upload_id")))
        await self._remove_upload(_canonical_upload_id(descriptor.get("companion_upload_id")))

    async def wait_closed_tasks(self) -> None:
        tasks = tuple(self._tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tasks = tuple(self._tasks)
        owned_ids = [
            uid
            for pair in (self._owned_uploads[task] for task in tasks)
            for uid in pair
            if uid is not None
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if owned_ids:
            cleanup_results = await asyncio.gather(
                *(self._remove_upload(upload_id) for upload_id in owned_ids),
                return_exceptions=True,
            )
            for result in cleanup_results:
                if isinstance(result, BaseException):
                    raise result


def parse_tables_param(raw: str | None) -> list[str] | None:
    """Parse and validate a comma-separated ``?tables=...`` projection parameter."""
    if not raw or not raw.strip():
        return None
    requested = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not requested:
        return None
    unknown = [name for name in requested if name not in _PROJECTABLE_ROOT_KEYS]
    if unknown:
        raise InvalidUploadOptionError(
            "unknown table(s) in tables parameter: " + strip_lone_surrogates(", ".join(unknown[:5]))
        )
    return list(dict.fromkeys(requested))


def project_tables(payload: Mapping[str, Any], tables: list[str]) -> dict[str, Any]:
    """Return a slim view of *payload* keeping envelope keys plus *tables*."""
    out: dict[str, Any] = {}
    for key in _ENVELOPE_ROOT_KEYS:
        if key in payload:
            out[key] = payload[key]
    for key in tables:
        if key in payload:
            out[key] = payload[key]
    return out


class NotAcceptableFormatError(Exception):
    """Raised when the request ``Accept`` header rejects all supported response formats."""


def _parse_qvalue(params: list[str]) -> float | None:
    q = 1.0
    for param in params:
        key, sep, val = param.partition("=")
        if sep and key.strip().lower() == "q":
            val_s = val.strip()
            if not _QVALUE_RE.fullmatch(val_s):
                return None
            q = float(val_s)
    return q


def accepts_gzip(accept_encoding: str | None) -> bool:
    """Return True if *accept_encoding* permits ``gzip`` under RFC 9110 q-values."""
    if not accept_encoding:
        return False
    gzip_q: float | None = None
    star_q: float | None = None
    for part in accept_encoding.split(","):
        tokens = [t.strip() for t in part.split(";") if t.strip()]
        if not tokens:
            continue
        coding = tokens[0].lower()
        q = _parse_qvalue(tokens[1:])
        if q is None:
            continue
        if coding in ("gzip", "x-gzip"):
            gzip_q = q if gzip_q is None else max(gzip_q, q)
        elif coding == "*":
            star_q = q if star_q is None else max(star_q, q)
    if gzip_q is not None:
        return gzip_q > 0.0
    return star_q is not None and star_q > 0.0


class GZipAcceptEncodingGuard:
    """ASGI middleware ensuring Starlette's ``GZipMiddleware`` respects ``gzip;q=0``."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            raw_headers = scope.get("headers", ())
            ae_vals = [
                v.decode("latin-1") for k, v in raw_headers if k.lower() == b"accept-encoding"
            ]
            if ae_vals and any("gzip" in v.lower() for v in ae_vals):
                combined = ", ".join(ae_vals)
                if not accepts_gzip(combined):
                    # Strip rejected gzip tokens so GZipMiddleware's substring check skips gzip
                    # while leaving other encodings (e.g. zstd) untouched for route handlers.
                    kept = [
                        part.strip()
                        for part in combined.split(",")
                        if part.strip()
                        and part.split(";", 1)[0].strip().lower() not in ("gzip", "x-gzip")
                    ]
                    new_headers = [
                        (k, v) for k, v in raw_headers if k.lower() != b"accept-encoding"
                    ]
                    if kept:
                        new_headers.append((b"accept-encoding", ", ".join(kept).encode("latin-1")))
                    scope = {**scope, "headers": new_headers}
        await self.app(scope, receive, send)


def resolve_response_format(query_format: str | None, accept_header: str) -> str:
    """Resolve ``?format=json|parquet|bibr`` or RFC 9110 ``Accept`` media ranges."""
    if query_format:
        norm = query_format.strip().lower()
        if norm in ("json", "parquet", "bibr"):
            return norm
        raise InvalidUploadOptionError("format must be 'json', 'parquet', or 'bibr'")
    raw_accept = (accept_header or "").strip()
    if not raw_accept:
        return "json"

    ranges: list[tuple[str, float]] = []
    for part in raw_accept.split(","):
        tokens = [t.strip() for t in part.split(";") if t.strip()]
        if not tokens:
            continue
        media_range = tokens[0].lower()
        if "/" not in media_range:
            continue
        q = _parse_qvalue(tokens[1:])
        if q is None:
            continue
        ranges.append((media_range, q))
    if not ranges:
        return "json"

    best: tuple[float, int, int, str] | None = None
    for fmt_name, media_type, default_pref in _SUPPORTED_RESPONSE_MEDIA_TYPES:
        main_type = media_type.split("/", 1)[0]
        # RFC 9110: most specific matching media range determines q for this representation.
        matched_spec = -1
        matched_q = 0.0
        for mr, q in ranges:
            if mr == media_type:
                spec = 2
            elif mr == f"{main_type}/*":
                spec = 1
            elif mr == "*/*":
                spec = 0
            else:
                continue
            if spec > matched_spec or (spec == matched_spec and q > matched_q):
                matched_spec = spec
                matched_q = q
        if matched_spec >= 0 and matched_q > 0.0:
            candidate = (matched_q, matched_spec, default_pref, fmt_name)
            if best is None or candidate > best:
                best = candidate

    if best is None:
        raise NotAcceptableFormatError(
            "Accept header does not allow application/json, "
            f"{ARCHIVE_MEDIA_TYPE}, or {PARQUET_MEDIA_TYPE}"
        )
    return best[3]


def validate_format_tables(fmt: str, tables: list[str] | None) -> None:
    """Reject incompatible ``format`` / ``tables`` combinations before doing work."""
    if fmt == "bibr" and tables:
        raise InvalidUploadOptionError("tables projection cannot be combined with format='bibr'")


def _safe_archive_stem(payload: Mapping[str, Any]) -> str:
    raw_id = payload.get("paper_id")
    if (
        isinstance(raw_id, str)
        and _SAFE_ARCHIVE_FILENAME_RE.fullmatch(raw_id)
        and not raw_id.endswith(".")
        and ".." not in raw_id
        and raw_id.split(".", 1)[0].lower() not in _WINDOWS_RESERVED_STEMS
    ):
        return raw_id
    return "paper"


def render_json_response(
    content: object,
    accept_encoding: str,
    *,
    tables: list[str] | None = None,
    fmt: str = "json",
) -> Response:
    """Render ``content`` as Zstd/gzip/plain JSON, nested Parquet, or ``.bibr`` off the event loop.

    Negotiates ``Content-Encoding`` via :func:`bibr.utils.compression.negotiate_encoding`
    (preferring ``zstd`` over ``gzip``). When *content* is a :class:`PreEncodedJson`
    already carrying pre-compressed Zstd bytes and the client accepts ``zstd`` (with no
    table projection), the bytes are served directly with zero decompression or recompression.
    """
    import io

    from bibr.serve.worker import PreEncodedJson
    from bibr.utils.compression import negotiate_encoding, zstd_compress
    from bibr.utils.json_fast import dumps_bytes, loads_bytes

    validate_format_tables(fmt, tables)

    if fmt == "bibr":
        from bibr.export.archive import write_archive_bytes

        payload = loads_bytes(content.data) if isinstance(content, PreEncodedJson) else content
        if not isinstance(payload, Mapping):
            raise InvalidUploadOptionError("Archive export requires a JSON object payload")
        arch_bytes = write_archive_bytes(
            [payload],
            compression_level=SERVE_ARCHIVE_COMPRESSION_LEVEL,
        )
        stem = _safe_archive_stem(payload)
        return Response(
            arch_bytes,
            media_type=ARCHIVE_MEDIA_TYPE,
            headers={
                "Content-Disposition": f'attachment; filename="{stem}.bibr"',
                "Vary": "Accept",
            },
        )

    if fmt == "parquet":
        from bibr.export.corpus import write_nested_parquet

        payload = loads_bytes(content.data) if isinstance(content, PreEncodedJson) else content
        if not isinstance(payload, Mapping):
            raise InvalidUploadOptionError("Parquet export requires a JSON object payload")
        buf = io.BytesIO()
        write_nested_parquet([payload], buf)
        return Response(
            buf.getvalue(),
            media_type=PARQUET_MEDIA_TYPE,
            headers={"Vary": "Accept"},
        )

    encoding = negotiate_encoding(accept_encoding)

    if isinstance(content, PreEncodedJson) and not tables:
        if encoding == "zstd":
            if content.zstd is not None and (
                content.raw_size is None or content.raw_size >= GZIP_MIN_BYTES
            ):
                return Response(
                    content.zstd,
                    media_type="application/json",
                    headers={"Content-Encoding": "zstd", "Vary": "Accept, Accept-Encoding"},
                )
            body = content.data
            if len(body) >= GZIP_MIN_BYTES:
                return Response(
                    content.zstd_bytes(level=3),
                    media_type="application/json",
                    headers={"Content-Encoding": "zstd", "Vary": "Accept, Accept-Encoding"},
                )
            return Response(body, media_type="application/json", headers={"Vary": "Accept"})
        body = content.data
        if encoding == "gzip" and len(body) >= GZIP_MIN_BYTES:
            return Response(
                gzip.compress(body, compresslevel=GZIP_COMPRESSLEVEL),
                media_type="application/json",
                headers={"Content-Encoding": "gzip", "Vary": "Accept, Accept-Encoding"},
            )
        return Response(body, media_type="application/json", headers={"Vary": "Accept"})

    if tables:
        obj = loads_bytes(content.data) if isinstance(content, PreEncodedJson) else content
        if isinstance(obj, Mapping):
            content = project_tables(obj, tables)

    try:
        # An export is plain JSON data, which renders to the same bytes without
        # jsonable_encoder's pure-Python copy (several times the encoding cost).
        body = dumps_bytes(content, allow_nan=False)
        media_type = "application/json"
    except TypeError:
        from fastapi.encoders import jsonable_encoder

        response = JSONResponse(jsonable_encoder(content))
        body = bytes(response.body)
        media_type = response.media_type

    if len(body) < GZIP_MIN_BYTES or encoding is None:
        return Response(body, media_type=media_type, headers={"Vary": "Accept"})
    if encoding == "zstd":
        return Response(
            zstd_compress(body, level=3),
            media_type=media_type,
            headers={"Content-Encoding": "zstd", "Vary": "Accept, Accept-Encoding"},
        )
    return Response(
        gzip.compress(body, compresslevel=GZIP_COMPRESSLEVEL),
        media_type=media_type,
        headers={"Content-Encoding": "gzip", "Vary": "Accept, Accept-Encoding"},
    )


def register_extract_route(
    app,
    store: UploadStore,
    tracker: InferenceDispatchTracker,
) -> None:
    """Mount the public multipart ingress route around private worker dispatch."""

    @app.post(PUBLIC_EXTRACT_PATH, openapi_extra=MULTIPART_OPENAPI_EXTRA)
    async def extract(  # pyright: ignore[reportUnusedFunction]
        request: Request,
    ):
        try:
            tables = parse_tables_param(request.query_params.get("tables"))
            fmt = resolve_response_format(
                request.query_params.get("format"),
                request.headers.get("accept", ""),
            )
            validate_format_tables(fmt, tables)
            stored, options = await persist_multipart_request(request, store)
            descriptor = stored.to_descriptor(options)
            descriptor["_raw_json"] = True
            request_id = getattr(request.state, "request_id", None)
            if request_id is not None:
                # Link the worker-side extract record back to this request's
                # per-request metering record (serve-8); the handoff ignores
                # unknown keys, and decode_request re-sanitizes the value.
                descriptor["request_id"] = request_id
            result = await tracker.submit(
                descriptor,
                request_state=request.state,
                admission=getattr(request.state, "upload_admission", None),
            )
        except EmptyUploadError:
            return JSONResponse({"detail": "Empty or missing file"}, status_code=400)
        except InvalidMultipartError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        except InvalidUploadOptionError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        except NotAcceptableFormatError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=406)
        except UploadTooLargeError:
            max_mib = store.max_size / 1024 / 1024
            return JSONResponse(
                {"detail": f"File too large (>{max_mib:.0f}MB)"},
                status_code=413,
            )
        except UploadStorageError:
            return JSONResponse({"detail": "Insufficient temporary storage"}, status_code=507)
        if isinstance(result, Response):
            return result
        return await asyncio.to_thread(
            render_json_response,
            result,
            request.headers.get("accept-encoding", ""),
            tables=tables,
            fmt=fmt,
        )


def _canonical_upload_id(upload_id: object) -> str | None:
    if not isinstance(upload_id, str):
        return None
    try:
        canonical_id = uuid.UUID(upload_id).hex
    except (ValueError, AttributeError):
        return None
    return canonical_id if canonical_id == upload_id else None


def _remove_owned_entry(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except IsADirectoryError:
        path.rmdir()
    except PermissionError:
        # macOS and Windows report EPERM/EACCES when unlink sees a directory.
        # Do not mistake a regular file's permission failure for a directory.
        if not path.is_dir() or path.is_symlink():
            raise
        path.rmdir()


def _remove_owned_entry_at(dir_fd: int, name: str) -> None:
    try:
        os.unlink(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return
    except IsADirectoryError:
        os.rmdir(name, dir_fd=dir_fd)
    except PermissionError:
        try:
            mode = os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(mode):
            raise
        os.rmdir(name, dir_fd=dir_fd)


def consume_upload_descriptor(
    root: str | Path,
    descriptor: Mapping[str, Any],
    *,
    max_size: int,
) -> tuple[bytes, str]:
    """Read and remove one verified, private upload handoff descriptor."""
    try:
        upload_id = descriptor["upload_id"]
    except (KeyError, TypeError):
        raise UploadIntegrityError("upload handoff validation failed") from None

    canonical_id = _canonical_upload_id(upload_id)
    if canonical_id is None:
        raise UploadIntegrityError("upload handoff validation failed")

    path = Path(root) / canonical_id
    try:
        try:
            filename = descriptor["filename"]
            expected_size = descriptor["size"]
            expected_digest = descriptor["sha256"]
        except (KeyError, TypeError):
            raise UploadIntegrityError("upload handoff validation failed") from None

        if not isinstance(filename, str) or not 0 < len(filename) <= 255:
            raise UploadIntegrityError("upload handoff validation failed")
        if (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or not 0 < expected_size <= max_size
        ):
            raise UploadIntegrityError("upload handoff validation failed")
        if (
            not isinstance(expected_digest, str)
            or len(expected_digest) != 64
            or any(char not in "0123456789abcdef" for char in expected_digest)
        ):
            raise UploadIntegrityError("upload handoff validation failed")

        # Windows has no O_NOFOLLOW. Check the entry before opening and compare
        # its identity with the handle so a replaced entry cannot be consumed.
        entry_stat = path.lstat()
        if not stat.S_ISREG(entry_stat.st_mode):
            raise UploadIntegrityError("upload handoff validation failed")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as handle:
            handle_stat = os.fstat(handle.fileno())
            if not stat.S_ISREG(handle_stat.st_mode) or not os.path.samestat(
                entry_stat, handle_stat
            ):
                raise UploadIntegrityError("upload handoff validation failed")
            if handle_stat.st_size != expected_size or handle_stat.st_size > max_size:
                raise UploadIntegrityError("upload handoff validation failed")
            # Single read avoids chunk-loop allocations and bytearray -> bytes copy.
            content = handle.read(expected_size + 1)
        if len(content) != expected_size or len(content) > max_size:
            raise UploadIntegrityError("upload handoff validation failed")
        actual_digest = hashlib.sha256(content).hexdigest()
        if not hmac.compare_digest(actual_digest, expected_digest):
            raise UploadIntegrityError("upload handoff validation failed")
        return content, actual_digest
    except UploadIntegrityError:
        raise
    except OSError:
        raise UploadIntegrityError("upload handoff validation failed") from None
    finally:
        try:
            _remove_owned_entry(path)
        except OSError:
            raise UploadIntegrityError("upload handoff validation failed") from None

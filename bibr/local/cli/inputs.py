"""Input file collection and output path resolution for the ``chew`` command."""

import os
import shutil
import sys
import tempfile
from pathlib import Path


def sample_paper_path() -> Path:
    """The synthetic one-page paper that ships with bibr (``bibr chew --sample``)."""
    from importlib import resources

    return Path(str(resources.files("bibr").joinpath("data", "sample_paper.pdf")))


def _resolve_single_output_path(output_path: Path, paper_path: Path, *, ext: str = ".json") -> Path:
    """Resolve the file to write a single-paper result to.

    If ``output_path`` is an existing directory (e.g. user passed ``-o foo/``),
    write inside as ``<paper_stem><ext>`` instead of trying to overwrite the
    directory itself.
    """
    from bibr.input.supported_files import file_stem_of

    if output_path.is_dir():
        return output_path / f"{file_stem_of(paper_path)}{ext}"
    return output_path


_PDF_MAGIC = b"%PDF-"
_DOCX_MAGIC = b"PK\x03\x04"  # ZIP container — DOCX/PPTX/XLSX/ePub/PMC ZIP share this prefix
_GZIP_MAGIC = b"\x1f\x8b"


def _zip_payload_suffix(data: bytes) -> str:
    """Distinguish supported ZIP-based stdin payloads with bounded member reads."""
    import io
    import zipfile

    from bibr.input.zip_limits import (
        ZipExpansionLimitError,
        only_standard_methods,
        read_zip_member_capped,
    )

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = set(zf.namelist())
            # A bzip2/LZMA member can inflate without bound when read.
            if not only_standard_methods(zf):
                return ".docx"
            if "mimetype" in names:
                try:
                    mimetype = (
                        read_zip_member_capped(zf, "mimetype", max_bytes=64)
                        .decode("utf-8", errors="ignore")
                        .strip()
                    )
                    if mimetype == "application/epub+zip":
                        return ".epub"
                except ZipExpansionLimitError:
                    return ".docx"
            if "word/document.xml" in names:
                return ".docx"
    except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, ValueError):
        return ".docx"
    # Validation checks the bundle and gives generic ZIPs an explicit refusal.
    return ".zip"


def _suffix_for_stdin_payload(data: bytes) -> str:
    """Return a supported suffix based on the magic bytes of *data*.

    The CLI input dispatcher (``input/validate.py``) infers handling from the
    file extension, so a piped DOCX with ``.pdf`` would mis-route. Sniffing
    the first few bytes is cheap and unambiguous for the supported types.
    """
    from bibr.input.sniff import (
        DOCX_MIME,
        EPUB_MIME,
        GZIP_MIME,
        HTML_MIME,
        PDF_MIME,
        XHTML_MIME,
        XML_MIME,
        sniff_mime_type,
    )

    if data[:5] == _PDF_MAGIC:
        return ".pdf"
    if data[:4] == _DOCX_MAGIC:
        return _zip_payload_suffix(data)
    if data[:2] == _GZIP_MAGIC:
        return ".tar.gz"
    mime = sniff_mime_type(data)
    if mime == PDF_MIME:
        return ".pdf"
    if mime == DOCX_MIME:
        return ".docx"
    if mime == EPUB_MIME:
        return ".epub"
    if mime == GZIP_MIME:
        return ".tar.gz"
    if mime == XML_MIME:
        return ".xml"
    if mime in (HTML_MIME, XHTML_MIME):
        return ".html"
    head = data.lstrip()[:512]
    head_low = head.lower()
    if head_low.startswith((b"<?xml", b"<article", b"<book-part", b"<pmc-articleset", b"<oai-pmh")):
        return ".xml"
    if head_low.startswith((b"<!doctype html", b"<html")) or b"<body" in head_low:
        return ".html"
    # Fall back to .pdf so existing behaviour for unknown payloads is unchanged.
    return ".pdf"


def _collect_files(inputs: list[str]) -> tuple[list[Path], int]:
    """Resolve input arguments to a list of file paths.

    Returns ``(files, missing_count)`` — ``missing_count`` is the number of
    inputs that didn't resolve to any file (missing path / dead glob), so the
    caller can fold them into its overall error count even when other inputs
    did resolve and processing proceeds.
    """
    import atexit

    from bibr.input.jats_bundle import filter_declared_supplements
    from bibr.input.supported_files import SUPPORTED_EXTENSIONS, file_extension_of

    files = []
    missing_paths: list[str] = []
    empty_dirs: list[str] = []
    supported_exts = SUPPORTED_EXTENSIONS
    for inp in inputs:
        # stdin support: read bytes into a temp file
        if inp == "-":
            data = sys.stdin.buffer.read()
            suffix = _suffix_for_stdin_payload(data)
            # A private directory, so the file can carry a fixed name: the
            # export's paper_id and source.file_name come from it, and a
            # random ``tmpq5tm9tt6`` there says nothing to whoever reads it.
            tmp_dir = Path(tempfile.mkdtemp(prefix="bibr-stdin-"))
            tmp_path = tmp_dir / f"stdin{suffix}"
            tmp_path.write_bytes(data)
            files.append(tmp_path)
            # Removed at interpreter exit: the path has to outlive this
            # function, and nothing else cleans it up.
            atexit.register(lambda d=tmp_dir: shutil.rmtree(d, ignore_errors=True))  # type: ignore[misc]
            continue

        p = Path(inp)
        if p.is_dir():
            dir_files = [
                child
                for child in sorted(p.iterdir())
                if file_extension_of(child) in supported_exts and child.is_file()
            ]
            dir_files = filter_declared_supplements(dir_files)
            if dir_files:
                files.extend(dir_files)
            else:
                empty_dirs.append(inp)
        elif p.is_file():
            files.append(p)
        else:
            # Try glob pattern
            from glob import glob

            matches = glob(inp)
            if matches:
                glob_files = [
                    Path(m)
                    for m in sorted(matches)
                    if Path(m).is_file() and file_extension_of(m) in supported_exts
                ]
                files.extend(filter_declared_supplements(glob_files))
            else:
                missing_paths.append(inp)

    if not files:
        from rich.console import Console
        from rich.markup import escape

        from bibr.local.cli import ui

        console = Console(stderr=True)
        if missing_paths:
            urls = [m for m in missing_paths if m.lower().startswith(("http://", "https://"))]
            ui.error(
                console,
                f"Path not found: {escape(', '.join(missing_paths))}",
                hint=(
                    "bibr chew reads local files: download the paper first, then pass its path."
                    if urls
                    else "Check for typos, or pass an existing PDF/DOCX/XML/HTML/ePub "
                    "file or directory."
                ),
            )
        elif empty_dirs:
            ui.error(
                console,
                "No .pdf, .docx, .xml, .nxml, .jats, .tar.gz, .tgz, .html, .htm, or .epub files in: "
                f"{escape(', '.join(empty_dirs))}",
            )
        else:
            ui.error(
                console,
                "No supported files found in the given path.",
                hint="bibr accepts .pdf, .docx, JATS/BITS (.xml, .nxml, .jats, .tar.gz, .tgz), .html/.htm, and .epub files.\n"
                "\n"
                "  bibr chew paper.pdf          # single file\n"
                "  bibr chew papers/            # directory of files",
            )
        sys.exit(1)

    # A file named outright is taken whatever its extension, and the pipeline
    # refuses it at its first stage. Allow explicitly-named .zip bundles to
    # reach validation (where non-JATS zips are refused cleanly).
    unsupported = [
        f
        for f in files
        if file_extension_of(f) not in supported_exts and file_extension_of(f) != ".zip"
    ]
    if unsupported and len(unsupported) == len(files):
        from rich.console import Console
        from rich.markup import escape

        from bibr.local.cli import ui

        names = ", ".join(f.name for f in unsupported)
        ui.error(
            Console(stderr=True),
            f"Unsupported file format: {escape(names)}",
            hint="bibr accepts .pdf, .docx, JATS/BITS (.xml, .nxml, .jats, .tar.gz, .tgz), .html/.htm, and .epub files.",
        )
        sys.exit(1)

    if missing_paths:
        from rich.console import Console
        from rich.markup import escape

        from bibr.local.cli import ui

        console = Console(stderr=True)
        for missing in missing_paths:
            ui.error(console, f"{escape(missing)}: file not found")

    return files, len(missing_paths)


def _prepare_output_path(raw: str | None, *, is_batch: bool) -> Path | None:
    """Resolve ``-o/--output`` and ensure the directory exists.

    Batch mode normally writes ``<dir>/<stem>.json`` (or ``.bibr``), so the
    directory is created — except when ``-o`` names a ``.bibr`` archive file
    (``-o corpus.bibr``), which packs all papers in the batch into one file
    and therefore needs only its parent directory. Never gate on arbitrary
    ``Path.suffix`` — dotted directory names (``Qwen3.5-4B``) still create a
    directory.

    Single-file mode writes directly to ``output_path`` (or, if it resolves
    to an existing directory, ``<stem>.json`` inside it — see
    ``_resolve_single_output_path``), so its *parent* directory must exist
    too — e.g. ``-o deep/new/dir/out.json`` must create ``deep/new/dir``
    instead of crashing with ``FileNotFoundError`` at write time.
    """
    if raw is None:
        return None
    output_path = Path(raw)
    if is_batch and output_path.suffix.lower() == ".bibr" and not output_path.is_dir():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path
    if is_batch:
        output_path.mkdir(parents=True, exist_ok=True)
    elif raw.endswith(("/", "\\")):
        # A trailing separator names a directory even for a single file
        # (``chew paper.xml -o results/``): create it here so the existing
        # single-output resolution below writes ``<dir>/<stem>.json``
        # instead of a FILE named ``results``. An existing directory needs
        # no creation and already resolves correctly. The input is still one
        # file named directly (not batch), so ``--paper-id`` still applies to
        # it. A FILE blocking the path raises FileExistsError (an
        # OSError), which the caller turns into a clean exit 2.
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _output_path_problem(raw: str | None, *, is_batch: bool) -> str | None:
    """Why ``-o`` cannot be written, checked without creating anything.

    The ``--dry-run`` counterpart of :func:`_prepare_output_path`: the
    directory that helper creates (or that holds the output file) must be a
    directory, or be creatable inside one, and be writable.
    """
    if raw is None:
        return None
    output_path = Path(raw)
    if is_batch and output_path.suffix.lower() == ".json" and not output_path.is_dir():
        # Only this suffix: a dotted directory name (``Qwen3.5-4B``) is fine,
        # but ``-o result.json`` for a folder of papers made a directory of
        # that name and filed the exports inside it.
        return (
            f"Cannot write output {raw!r}: several papers write one JSON file each, "
            "so -o must name a directory (for example -o results/)"
        )
    if is_batch and output_path.suffix.lower() == ".bibr" and not output_path.is_dir():
        directory = output_path.parent
    elif is_batch or raw.endswith(("/", "\\")) or output_path.is_dir():
        directory = output_path
    else:
        directory = output_path.parent
    existing = directory
    while not existing.exists() and existing.parent != existing:
        existing = existing.parent
    if not existing.is_dir():
        return f"Cannot write output {raw!r}: {existing} is not a directory"
    if not os.access(existing, os.W_OK):
        return f"Cannot write output {raw!r}: {existing} is not writable"
    return None


def _batch_output_names(stem: str) -> tuple[str, ...]:
    """The files batch ``chew -o`` writes for an input with *stem*: its export
    and the sidecars ``LocalArtifactSink`` puts beside it."""
    export = f"{stem}.json"
    return (export, f"{stem}.core.json", f"{export}.receipt.json", f"{export}.enrichment.json")


def _find_stem_collisions(files: list[Path], *, sidecars: bool = False) -> dict[str, list[Path]]:
    """Group batch input files by the output files they write, returning one
    name per group of 2+ files that would write the same file.

    Batch output writes ``<dir>/<stem>.json``, so files from different
    directories that share a stem (``a/x.pdf`` + ``b/x.pdf``) would silently
    overwrite one result with the other. With *sidecars* (a run that writes
    files, so ``LocalArtifactSink`` puts them beside each export) those count
    too: the core ``x.core.json`` of ``x.pdf`` is the export of ``x.core.pdf``.

    Names are compared case-insensitively: on the default macOS/Windows
    filesystems ``x.json`` and ``X.json`` are the same directory entry, so
    ``a/x.pdf`` + ``b/X.PDF`` collide just as surely as an exact-case match.
    """
    from bibr.input.supported_files import file_stem_of

    by_name: dict[str, list[Path]] = {}
    for f in files:
        stem = file_stem_of(f)
        names = _batch_output_names(stem) if sidecars else (f"{stem}.json",)
        for name in names:
            by_name.setdefault(name.casefold(), []).append(f)
    # Files sharing a stem share every sidecar name too: name the export only.
    collisions: dict[str, list[Path]] = {}
    for name, paths in by_name.items():
        if len(paths) > 1 and paths not in collisions.values():
            collisions[name] = paths
    return collisions

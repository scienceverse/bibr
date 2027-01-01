"""Input file validation module.

Validates input files by detecting MIME types, checking file type support,
cross-referencing extensions against detected content types, and populating
InputFile validation flags. Content types come from the pure-Python rules in
:mod:`bibr.input.sniff`, so validation needs no system library.
"""

import codecs
import hashlib
import logging
import zipfile
import zlib
from pathlib import Path

from bibr.exceptions import InputValidationError
from bibr.input.file import InputFile, InputFormat
from bibr.input.jats_bundle import (
    inspect_jats_tar_gz_bundle,
    inspect_jats_xml_bytes,
    try_inspect_jats_zip_bundle,
    unwrap_jats_tree,
)
from bibr.input.sniff import EXECUTABLE_MIMES, detect_mime_type
from bibr.input.supported_files import (
    JATS_ARCHIVE_EXTENSIONS,
    JATS_XML_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    UNSUPPORTED_EXTENSIONS,
    SupportedFileType,
    UnsupportedFileType,
    file_extension_of,
    file_type_for_extension,
)
from bibr.input.zip_limits import only_standard_methods, uncompressed_size_within

logger = logging.getLogger(__name__)

# Content MIME types distinctive enough (magic bytes) that an extension mismatch
# means the file is mislabeled/spoofed, not a fuzzy guess. html<->xml overlap
# (XHTML is both), so they are intentionally excluded (audit L8).
_STRICT_MISMATCH_MIMES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/epub+zip",
    }
)

# Mapping from MIME type to expected extensions for cross-validation
_MIME_TO_EXTENSIONS: dict[str, set[str]] = {
    "application/pdf": {".pdf"},
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": {".docx"},
    "application/zip": {".docx", ".epub", ".zip"},
    "application/x-zip": {".docx", ".epub", ".zip"},
    "application/x-zip-compressed": {".docx", ".epub", ".zip"},
    "application/xml": {".xml", ".nxml", ".jats"},
    "text/xml": {".xml", ".nxml", ".jats"},
    "application/gzip": {".tar.gz", ".tgz"},
    "application/x-gzip": {".tar.gz", ".tgz"},
    "application/x-tar": {".tar.gz", ".tgz"},
    "text/html": {".html", ".htm"},
    "application/xhtml+xml": {".html", ".htm"},
    "application/epub+zip": {".epub"},
}


def _check_extension_mime_consistency(extension: str, detected_mime: str) -> bool:
    """Check whether the file extension is consistent with the detected MIME type.

    Args:
        extension: File extension including dot, e.g. ".pdf".
        detected_mime: MIME type detected from file content.

    Returns:
        True if consistent (or if no mapping exists), False if mismatch detected.
    """
    expected_extensions = _MIME_TO_EXTENSIONS.get(detected_mime)
    if expected_extensions is None:
        # No mapping for this MIME type, assume consistent
        return True
    return extension.lower() in expected_extensions


def _pdfium_open_verdict(file_content: bytes) -> str:
    """Open *file_content* with pypdfium2: ``ok``, ``password``, ``error``.

    Returns ``unavailable`` when pypdfium2 is not installed, so callers fall
    back to the byte heuristics. The PDF validation below computes this once
    per file and derives both the corruption and the encryption verdicts from
    it, so both agree on what the reader itself accepts.
    """
    try:
        import pypdfium2
        import pypdfium2_raw

        password_code: int | None = pypdfium2_raw.FPDF_ERR_PASSWORD
    except ImportError:
        try:
            import pypdfium2

            password_code = None
        except ImportError:
            return "unavailable"
    from bibr.ocr.utils import pdfium_lock

    with pdfium_lock:
        try:
            doc = pypdfium2.PdfDocument(file_content)
        except pypdfium2.PdfiumError as exc:
            err_code = getattr(exc, "err_code", None)
            if err_code is not None:
                return (
                    "password"
                    if (err_code == password_code if password_code is not None else err_code == 4)
                    else "error"
                )
            msg = str(exc).lower()
            return "password" if ("password" in msg or "encrypt" in msg) else "error"
        try:
            doc.close()
        except Exception:  # noqa: S110
            pass
        return "ok"


def _check_pdf_corruption(file_content: bytes, *, verdict: str | None = None) -> bool:
    """Check if a PDF file appears corrupted.

    pypdfium2 is ground truth when installed: a document it opens is readable
    even with leading bytes before ``%PDF-`` (a BOM, download padding) or
    trailing data after ``%%EOF`` (stamping), both of which the reader
    tolerates. A password error means encrypted, not corrupt. When pypdfium2
    cannot read the file — or is not installed — the byte heuristics decide,
    so a file with intact markers still reaches the parse stage (which reports
    the richer error) instead of being rejected here.

    Args:
        file_content: Raw PDF bytes.
        verdict: A cached :func:`_pdfium_open_verdict` for these bytes, so the
            document is opened once per file. Computed here when omitted.

    Returns:
        True if the file appears corrupted.
    """
    if verdict is None:
        verdict = _pdfium_open_verdict(file_content)
    if verdict == "ok" or verdict == "password":
        return False
    if b"%PDF-" not in file_content[:1024]:
        return True
    # %%EOF should appear near the end.  Spec allows trailing whitespace or
    # comments after it, so search the last 8 KiB rather than the last 1 KiB.
    tail = file_content[-8192:] if len(file_content) > 8192 else file_content
    return tail.rfind(b"%%EOF") < 0


# OLE Compound File magic. A .docx that starts with this is not a zip —
# it is either a password-protected Office file (encrypted OOXML is stored
# inside a CFB container) or a legacy binary .doc renamed to .docx.
_CFB_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

# The EncryptedPackage stream name as stored on disk. MS-CFB directory entry
# names are UTF-16LE, so the ASCII bytes never appear in a real encrypted
# file — search the on-disk encoding instead (audit input-parsers-22).
_ENCRYPTED_PACKAGE_NAME_UTF16 = "EncryptedPackage".encode("utf-16-le")


def _cfb_has_encrypted_package(file_content: bytes) -> bool:
    """True when a CFB container carries the ``EncryptedPackage`` stream."""
    return _ENCRYPTED_PACKAGE_NAME_UTF16 in file_content


# Declared-uncompressed-size ceilings. A tiny stored zip entry can claim
# gigabytes of uncompressed payload (zip bomb) that python-docx would
# happily inflate downstream; reject such archives at validation.
_DOCX_DOCUMENT_XML_MAX_BYTES = 64 * 1024 * 1024
_DOCX_TOTAL_UNCOMPRESSED_MAX_BYTES = 128 * 1024 * 1024
_DOCX_MAX_ENTRIES = 10_000
_DOCX_MAX_COMPRESSION_RATIO = 100


def _check_html_corruption(
    file_content: bytes, *, html_parser: str = "lxml"
) -> tuple[bool, object | None]:
    """Check HTML content and return a reusable parsed DOM when valid."""
    try:
        from bibr.input.html_native import inspect_html
    except Exception:  # noqa: BLE001
        logger.warning("HTML validation helper unavailable", exc_info=True)
        return True, None
    has_content, soup = inspect_html(file_content, parser=html_parser)  # type: ignore[arg-type]
    return not has_content, soup


def _check_epub_corruption(file_content: bytes) -> tuple[bool, object | None]:
    """Check an ePub and return its reusable parsed package when valid."""
    try:
        from bibr.input.epub_native import read_epub_document
    except Exception:  # noqa: BLE001
        logger.warning("ePub validation helper unavailable", exc_info=True)
        return True, None
    try:
        document = read_epub_document(file_content)
    except Exception:
        return True, None
    return False, document


def _inspect_docx(file_content: bytes) -> tuple[bool, bool]:
    """Return ``(is_corrupted, is_encrypted)`` for DOCX input in a single ZIP open."""
    import io

    if file_content.startswith(_CFB_MAGIC):
        has_enc = _cfb_has_encrypted_package(file_content)
        return (not has_enc), has_enc
    try:
        with zipfile.ZipFile(io.BytesIO(file_content)) as zf:
            entries = zf.infolist()
            encrypted = any(info.flag_bits & 0x1 for info in entries)
            doc_info = next(
                (info for info in entries if info.filename == "word/document.xml"), None
            )
            if doc_info is None:
                return True, encrypted
            if encrypted:
                # Zip-level member encryption: intact archive, not corrupt.
                return False, True
            if not only_standard_methods(zf):
                logger.warning("DOCX uses a compression method OPC does not permit")
                return True, False
            if len(entries) > _DOCX_MAX_ENTRIES:
                logger.warning("DOCX contains too many archive entries: %d", len(entries))
                return True, False
            document_size = doc_info.file_size
            total_size = sum(info.file_size for info in entries)
            total_compressed = sum(info.compress_size for info in entries)
            compression_ratio = total_size / max(total_compressed, 1)
            if (
                document_size > _DOCX_DOCUMENT_XML_MAX_BYTES
                or total_size > _DOCX_TOTAL_UNCOMPRESSED_MAX_BYTES
                or compression_ratio > _DOCX_MAX_COMPRESSION_RATIO
            ):
                logger.warning(
                    "DOCX archive exceeds expansion limits: document.xml=%d B, "
                    "total=%d B, compressed=%d B, ratio=%.1f",
                    document_size,
                    total_size,
                    total_compressed,
                    compression_ratio,
                )
                return True, False
            if not uncompressed_size_within(
                zf, "word/document.xml", max_bytes=_DOCX_DOCUMENT_XML_MAX_BYTES
            ):
                logger.warning("DOCX document.xml exceeds real-byte expansion limit")
                return True, False
            return False, False
    except zipfile.BadZipFile:
        return True, False
    except (RuntimeError, OSError, EOFError, ValueError, zlib.error):
        logger.warning("DOCX archive could not be read", exc_info=True)
        return True, False


def _xml_localname(el) -> str:
    tag = el.tag
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _inspect_jats_root_with_tree(file_content: bytes) -> tuple[bool, str, int, object | None]:
    """Return ``(is_corrupted, effective_root, article_children, parsed_root)`` for XML input."""
    from bibr.input.xml_entities import parse_xml

    try:
        root = parse_xml(file_content)
    except Exception:
        return True, "", 0, None

    try:
        doc = unwrap_jats_tree(root)
    except InputValidationError:
        localname = _xml_localname(root)
        if localname == "pmc-articleset":
            articles = [
                child
                for child in root
                if isinstance(getattr(child, "tag", None), str)
                and _xml_localname(child) == "article"
            ]
            return False, "pmc-articleset", len(articles), None
        return False, localname, 0, None
    count = 1 if doc.dialect == "pmc-articleset" else 0
    return False, _xml_localname(doc.root), count, doc.root


def _inspect_jats_root(file_content: bytes) -> tuple[bool, str, int]:
    """Return ``(is_corrupted, effective_root, article_children)`` for XML input."""
    corrupted, localname, count, _ = _inspect_jats_root_with_tree(file_content)
    return corrupted, localname, count


def _check_jats_article(file_content: bytes) -> tuple[bool, bool]:
    """Inspect XML input for JATS/BITS suitability via the shared hardened parser."""
    try:
        corrupted, doc = inspect_jats_xml_bytes(file_content)
    except InputValidationError:
        return False, False
    return corrupted, (not corrupted and doc is not None)


_PAIRING_ROOTS = frozenset(
    {"article", "book", "book-part-wrapper", "book-part", "pmc-articleset", "OAI-PMH"}
)


def is_jats_xml_head(head: bytes, *, complete: bool) -> bool:
    """Check a bounded XML sample before pairing a PDF with its sibling.

    Validate short documents in full. A prefix can only indicate a candidate
    for full validation. It cannot establish that a wrapper holds one article.
    """
    from lxml import etree

    if not head or detect_mime_type(head) in _STRICT_MISMATCH_MIMES | EXECUTABLE_MIMES:
        return False
    if complete:
        return _check_jats_article(head)[1]

    # libxml2's push parser needs an explicit hint for a UTF-32 BOM,
    # unlike the whole-document parser used during validation.
    encoding = "UTF-32" if head.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)) else None
    try:
        parser = etree.XMLPullParser(
            events=("start",),
            encoding=encoding,
            # Missing standard namespace prefixes are resolved at full parse.
            recover=True,
            resolve_entities=False,
            no_network=True,
            huge_tree=False,
        )
        # Don't close a partial document. It can end mid-tag or mid-character.
        parser.feed(head)
        first = next(parser.read_events(), None)
    except (etree.LxmlError, LookupError, ValueError):
        return False
    if first is None:
        return False
    el = first[1]
    if _xml_localname(el) not in _PAIRING_ROOTS:
        return False
    nsmap = getattr(el, "nsmap", None) or {}
    tag = getattr(el, "tag", "") or ""
    all_ns = [tag] + [v for v in nsmap.values() if isinstance(v, str)]
    return not any("elsevier.com/xml/" in s.lower() for s in all_ns)


def _check_pdf_encryption(file_content: bytes, *, verdict: str | None = None) -> bool:
    """Check if a PDF is encrypted by attempting to open it.

    Uses the shared :func:`_pdfium_open_verdict` as ground truth — only PDFs
    that actually require a password to open are flagged as encrypted. PDFs
    with restrictive permissions (e.g. "no printing") that open without a
    password are correctly treated as readable, and PDFs that merely mention
    the literal ``/Encrypt`` in body text or comments no longer trigger a
    false positive. The legacy tail scan runs only when pypdfium2 is not
    installed.

    The :data:`bibr.ocr.utils.pdfium_lock` is held for the document
    lifetime — PDFium's global C state is not thread-safe.

    Args:
        file_content: Raw PDF bytes.
        verdict: A cached :func:`_pdfium_open_verdict` for these bytes, so the
            document is opened once per file. Computed here when omitted.

    Returns:
        True if the file is password-protected.
    """
    if verdict is None:
        verdict = _pdfium_open_verdict(file_content)
    if verdict == "password":
        return True
    if verdict in ("ok", "error"):
        return False
    # pypdfium2 is not installed: fall back to the legacy tail scan.
    tail = file_content[-16384:] if len(file_content) > 16384 else file_content
    return b"/Encrypt" in tail


def validate_input_file(
    file_path: Path | str,
    file_content: bytes,
    file_hash: str | None = None,
    *,
    html_parser: str = "lxml",
) -> InputFile:
    """Validate an input file and return a fully populated InputFile.

    Performs the following checks in order:
    1. Extension-based support check (is_supported)
    2. MIME type detection from content (populates InputFormat.detected_mime_type)
    3. Cross-validation of extension vs MIME type
    4. Format-specific checks (PDF corruption/encryption)
    5. Sets is_valid = is_supported and not is_corrupted and not is_encrypted

    Args:
        file_path: Path to the file (used for extension and name).
        file_content: Raw bytes of the file.

    Returns:
        Fully populated InputFile with all validation flags set.

    Raises:
        InputValidationError: If the file is in a known-unsupported format
            (e.g., .exe, .zip) to fail fast with a clear message.
    """
    input_file = InputFile(path=file_path)
    input_file.file_hash = file_hash or hashlib.sha256(file_content).hexdigest()[:16]

    extension = file_extension_of(file_path)

    # Narrowly-validated PMC JATS .zip bundle exception before the generic .zip
    # refusal. Generic .zip, DOCX, ePub, .bibr, and non-JATS XML archives still
    # fall through to UnsupportedFileType.ZIP.
    jats_zip_result: tuple[bool, bool, bool, object | None] | None = None
    if extension == UnsupportedFileType.ZIP:
        jats_zip_result = try_inspect_jats_zip_bundle(file_content)
        if jats_zip_result[0]:
            _, zip_corrupted, zip_encrypted, zip_doc = jats_zip_result
            detected_mime = detect_mime_type(file_content)
            input_file.is_supported = detected_mime not in (
                _STRICT_MISMATCH_MIMES | EXECUTABLE_MIMES
            )
            input_file.input_format = InputFormat(
                file_extension=extension,
                detected_mime_type=detected_mime,
                file_type="XML",
            )
            input_file.is_corrupted = zip_corrupted
            input_file.is_encrypted = zip_encrypted
            if not zip_corrupted and not zip_encrypted and zip_doc is not None:
                input_file.native_artifact = zip_doc
            input_file.is_valid = (
                input_file.is_supported
                and not input_file.is_corrupted
                and not input_file.is_encrypted
            )
            return input_file

    # Fail fast for known-unsupported types
    if extension in UNSUPPORTED_EXTENSIONS:
        formats = ", ".join(file_type.value for file_type in SupportedFileType)
        hint = " (save it as .docx)" if extension == UnsupportedFileType.DOC else ""
        raise InputValidationError(
            f"File type '{extension}' is explicitly unsupported{hint}; bibr reads {formats} files"
        )

    # Check extension support
    input_file.is_supported = extension in SUPPORTED_EXTENSIONS

    # Detect MIME type from content
    detected_mime = detect_mime_type(file_content)

    # Resolve canonical runtime file type from extension
    file_type = file_type_for_extension(extension)

    input_file.input_format = InputFormat(
        file_extension=extension,
        detected_mime_type=detected_mime,
        file_type=file_type,
    )

    # Cross-check extension vs MIME type
    if not _check_extension_mime_consistency(extension, detected_mime):
        logger.warning(
            f"Extension/MIME mismatch for {input_file.file_name}: "
            f"extension={extension}, detected_mime={detected_mime}"
        )
        # Reject when the content is an unambiguous document type the extension
        # misrepresents, rather than dispatching by the spoofable extension (L8).
        # Scoped to distinctive magic-byte formats — html<->xml overlap, so
        # those stay warn-only to avoid false rejects.
        if detected_mime in _STRICT_MISMATCH_MIMES:
            input_file.is_supported = False

    # If MIME indicates dangerous or unsupported content regardless of extension
    if detected_mime in EXECUTABLE_MIMES:
        logger.warning(
            f"MIME type {detected_mime} indicates executable content for {input_file.file_name}"
        )
        input_file.is_supported = False

    # Format-specific checks
    if extension == ".pdf":
        # One open derives both verdicts, so corruption and encryption agree
        # on what the reader itself accepts.
        pdf_verdict = _pdfium_open_verdict(file_content)
        input_file.is_corrupted = _check_pdf_corruption(file_content, verdict=pdf_verdict)
        input_file.is_encrypted = _check_pdf_encryption(file_content, verdict=pdf_verdict)
    elif extension == ".docx":
        input_file.is_corrupted, input_file.is_encrypted = _inspect_docx(file_content)
    elif extension in JATS_XML_EXTENSIONS:
        try:
            corrupted, jats_doc = inspect_jats_xml_bytes(file_content)
        except InputValidationError as exc:
            logger.warning(str(exc))
            raise
        input_file.is_corrupted = corrupted
        if not corrupted and jats_doc is not None:
            input_file.native_artifact = jats_doc
    elif extension in JATS_ARCHIVE_EXTENSIONS:
        try:
            corrupted, jats_doc = inspect_jats_tar_gz_bundle(file_content)
        except InputValidationError as exc:
            logger.warning(str(exc))
            raise
        input_file.is_corrupted = corrupted
        if not corrupted and jats_doc is not None:
            input_file.native_artifact = jats_doc
    elif extension in (".html", ".htm"):
        input_file.is_corrupted, input_file.native_artifact = _check_html_corruption(
            file_content, html_parser=html_parser
        )
    elif extension == ".epub":
        input_file.is_corrupted, input_file.native_artifact = _check_epub_corruption(file_content)

    # Derive is_valid
    input_file.is_valid = (
        input_file.is_supported and not input_file.is_corrupted and not input_file.is_encrypted
    )

    logger.debug(
        f"Validated {input_file.file_name}: "
        f"supported={input_file.is_supported}, valid={input_file.is_valid}, "
        f"mime={detected_mime}, type={file_type}"
    )

    return input_file

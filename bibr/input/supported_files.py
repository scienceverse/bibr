from enum import StrEnum
from pathlib import Path


class SupportedFileType(StrEnum):
    """File types that bibr can process."""

    PDF = ".pdf"
    DOCX = ".docx"
    XML = ".xml"  # JATS/BITS XML — parsed natively, skips OCR
    NXML = ".nxml"  # PMC / JATS XML extension
    JATS = ".jats"  # JATS XML extension
    TAR_GZ = ".tar.gz"  # Legacy PMC OA tar.gz package
    TGZ = ".tgz"  # Legacy PMC OA tgz package
    HTML = ".html"  # Publisher/article HTML — parsed natively, skips OCR
    HTM = ".htm"
    EPUB = ".epub"  # ePub archive — XHTML spine parsed natively, skips OCR


class UnsupportedFileType(StrEnum):
    """Known file types that bibr explicitly refuses."""

    DOC = ".doc"  # legacy Word — convert to .docx
    EXE = ".exe"
    ZIP = ".zip"  # generic zip refused; narrowly-validated PMC JATS bundles accepted via sniff
    TEX = ".tex"  # just .tex isn't enough for us to infer anything, we need dependencies


# Convenience sets for quick lookups
SUPPORTED_EXTENSIONS: set[str] = {ft.value for ft in SupportedFileType}
UNSUPPORTED_EXTENSIONS: set[str] = {ft.value for ft in UnsupportedFileType}

JATS_XML_EXTENSIONS: frozenset[str] = frozenset(
    {SupportedFileType.XML.value, SupportedFileType.NXML.value, SupportedFileType.JATS.value}
)
JATS_ARCHIVE_EXTENSIONS: frozenset[str] = frozenset(
    {SupportedFileType.TAR_GZ.value, SupportedFileType.TGZ.value}
)
JATS_ALL_EXTENSIONS: frozenset[str] = JATS_XML_EXTENSIONS | JATS_ARCHIVE_EXTENSIONS


def raw_file_extension_of(path: Path | str) -> str:
    """Return the effective file extension preserving case, recognizing ``.tar.gz``."""
    p = Path(path)
    if p.name.lower().endswith(".tar.gz"):
        return p.name[-7:]
    return p.suffix


def file_extension_of(path: Path | str) -> str:
    """Return the lowercased effective file extension, recognizing ``.tar.gz``."""
    return raw_file_extension_of(path).lower()


def file_stem_of(path: Path | str) -> str:
    """Return the filename stem, stripping compound ``.tar.gz`` cleanly."""
    p = Path(path)
    if p.name.lower().endswith(".tar.gz"):
        return p.name[:-7]
    return p.stem


def is_jats_xml_extension(path_or_ext: Path | str) -> bool:
    """True when *path_or_ext* is a bare JATS/BITS XML suffix (``.xml``/``.nxml``/``.jats``)."""
    return (
        isinstance(path_or_ext, str) and path_or_ext.lower() in JATS_XML_EXTENSIONS
    ) or file_extension_of(path_or_ext) in JATS_XML_EXTENSIONS


def is_jats_extension(path_or_ext: Path | str) -> bool:
    """True when *path_or_ext* routes to the JATS/BITS XML pipeline."""
    return (
        isinstance(path_or_ext, str) and path_or_ext.lower() in JATS_ALL_EXTENSIONS
    ) or file_extension_of(path_or_ext) in JATS_ALL_EXTENSIONS


def file_type_for_extension(ext: str) -> str:
    """Canonical runtime ``InputFormat.file_type`` for an extension."""
    if ext.lower() in JATS_ALL_EXTENSIONS:
        return "XML"
    return {".pdf": "PDF", ".docx": "DOCX", ".html": "HTML", ".htm": "HTM", ".epub": "EPUB"}.get(
        ext.lower(), "UNKNOWN"
    )

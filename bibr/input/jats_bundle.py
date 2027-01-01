"""Validated JATS/BITS/OAI-PMH document unwrapping, PMC bundles, and safe image loading.

Centralizes:
- Unwrapping JATS ``<article>``, BITS ``<book-part-wrapper>`` / ``<book-part>``
  / single-part ``<book>``, single-article ``<pmc-articleset>``, and single-record
  ``<OAI-PMH><GetRecord>`` payloads while rejecting GROBID TEI, Elsevier
  ScienceDirect XML, and non-JATS ``<article>`` roots.
- In-memory inspection of legacy PMC OA ``.tar.gz``/``.tgz`` packages and
  narrowly-validated JATS ``.zip`` bundles with strict decompression, ratio,
  entry-count, path-safety, symlink, and image-size caps.
- Safe opt-in loading of sibling raster images from a local PMC per-article
  directory (refusing symlinks, path traversal, SVG/XML spoofs, and oversize
  images), plus discovering XML-declared ``<supplementary-material>`` filenames
  so directory runs do not queue supplements as independent papers.
"""

from __future__ import annotations

import io
import logging
import os
import posixpath
import stat
import tarfile
import zipfile
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from bibr.exceptions import InputValidationError
from bibr.input.supported_files import JATS_XML_EXTENSIONS, file_extension_of
from bibr.input.xml_entities import parse_xml
from bibr.input.zip_limits import (
    ZipExpansionLimitError,
    only_standard_methods,
    read_zip_member_capped,
)

logger = logging.getLogger(__name__)

# Hard archive & asset bounds (defense in depth against zip/gzip/image bombs).
MAX_ARCHIVE_COMPRESSED_BYTES = 128 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 1_000
MAX_ARCHIVE_TOTAL_UNCOMPRESSED = 128 * 1024 * 1024
MAX_ARCHIVE_COMPRESSION_RATIO = 100
MAX_XML_BYTES = 32 * 1024 * 1024
MAX_PDF_BYTES = 64 * 1024 * 1024
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_AGGREGATE_IMAGE_BYTES = 64 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_FRAMES = 8

_RASTER_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif", ".tiff", ".bmp")
_NESTED_ARCHIVE_EXTENSIONS = frozenset(
    {".tar", ".gz", ".tgz", ".zip", ".bz2", ".xz", ".7z", ".rar", ".tar.gz", ".tar.bz2", ".tar.xz"}
)
_JATS_ARTICLE_CHILDREN = frozenset(
    {
        "front",
        "body",
        "back",
        "front-stub",
        "sub-article",
        "response",
        "floats-group",
        "floats-wrap",
    }
)
_BITS_PART_CHILDREN = frozenset(
    {
        "book-part-meta",
        "front-matter",
        "body",
        "back",
        "floats-group",
        "sub-article",
        "response",
        "named-book-part-body",
    }
)
_DISALLOWED_NAMESPACE_SUBSTRINGS = (
    "elsevier.com/xml/",
    "docbook.org/ns/docbook",
    "w3.org/1999/xhtml",
    "tei-c.org/ns",
)


@dataclass
class ValidatedJatsDocument:
    """Validated JATS/BITS payload carried from validation to ``JatsHandlingStage``."""

    root: Any
    dialect: str  # "jats" | "bits" | "pmc-articleset" | "oai-pmh"
    book_meta: Any | None = None
    xml_bytes: bytes | None = None
    source_xml_name: str | None = None
    assets: dict[str, bytes] = field(default_factory=dict)
    companion_pdf_bytes: bytes | None = None
    companion_pdf_name: str | None = None


class ArchiveSecurityError(Exception):
    """Raised when an archive violates decompression, path, or member safety limits."""


class _AmbiguousBundleError(InputValidationError):
    """Multiple articles make the primary document ambiguous."""


def _ln(el: Any) -> str:
    tag = getattr(el, "tag", None)
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _ns(el: Any) -> str:
    tag = getattr(el, "tag", None)
    if isinstance(tag, str) and tag.startswith("{") and "}" in tag:
        return tag[1 : tag.index("}")]
    return ""


def _has_disallowed_namespace(el: Any) -> str | None:
    """Return the matched disallowed namespace hint if *el* uses a non-JATS schema."""
    # A JATS article can declare XHTML for its tables. Check the namespace
    # of the root itself, plus Elsevier's publisher-specific vocabularies.
    low = _ns(el).lower()
    for bad in _DISALLOWED_NAMESPACE_SUBSTRINGS:
        if bad in low:
            return bad
    if any("elsevier.com/xml/" in uri.lower() for uri in (el.nsmap or {}).values()):
        return "elsevier.com/xml/"
    return None


def _child_elements(el: Any) -> list[Any]:
    return [c for c in el if isinstance(getattr(c, "tag", None), str)]


def _first_child(el: Any, name: str) -> Any | None:
    for c in el:
        if isinstance(getattr(c, "tag", None), str) and _ln(c) == name:
            return c
    return None


def _validate_article_element(el: Any) -> None:
    bad_ns = _has_disallowed_namespace(el)
    if bad_ns is not None:
        if "elsevier" in bad_ns:
            raise InputValidationError(
                "Elsevier ScienceDirect XML is not supported; only JATS/BITS XML is supported"
            )
        raise InputValidationError("XML input must be a JATS <article> document")
    children = _child_elements(el)
    if children and not any(_ln(c) in _JATS_ARTICLE_CHILDREN for c in children):
        raise InputValidationError(
            "XML <article> root does not contain JATS elements; only JATS/BITS XML is supported"
        )


def _unwrap_bits(root: Any) -> tuple[Any, Any | None]:
    """Unwrap BITS ``<book-part-wrapper>``, ``<book-part>``, or single-part ``<book>``."""
    bad_ns = _has_disallowed_namespace(root)
    if bad_ns is not None:
        raise InputValidationError("XML input must be a JATS <article> or BITS document")
    ln = _ln(root)
    if sum(1 for _ in root.iterdescendants("{*}book-part")) > (0 if ln == "book-part" else 1):
        raise InputValidationError(
            "BITS contains multiple <book-part> chapters; only single-part BITS documents are supported"
        )
    if ln == "book-part-wrapper":
        book_meta = _first_child(root, "book-meta")
        parts = [c for c in _child_elements(root) if _ln(c) == "book-part"]
        if len(parts) == 1:
            return _unwrap_bits(parts[0])[0], book_meta
        if (
            _first_child(root, "book-part-meta") is not None
            or _first_child(root, "body") is not None
        ):
            return root, book_meta
        raise InputValidationError("BITS <book-part-wrapper> contains no <book-part> content")
    if ln == "book-part":
        children = _child_elements(root)
        if children and not any(_ln(c) in _BITS_PART_CHILDREN for c in children):
            raise InputValidationError(
                "XML <book-part> root does not contain BITS elements; only JATS/BITS XML is supported"
            )
        return root, None
    if ln == "book":
        book_meta = _first_child(root, "book-meta")
        book_body = _first_child(root, "book-body")
        parts = (
            [c for c in _child_elements(book_body) if _ln(c) == "book-part"]
            if book_body is not None
            else [c for c in _child_elements(root) if _ln(c) == "book-part"]
        )
        if len(parts) == 1:
            return _unwrap_bits(parts[0])[0], book_meta
        raise InputValidationError("BITS <book> contains no <book-part> chapter")
    raise InputValidationError("XML input must be a JATS <article> or BITS document")


def _unwrap_oai_pmh(root: Any) -> ValidatedJatsDocument:
    """Unwrap a single live OAI-PMH ``<GetRecord>`` wrapping JATS or BITS."""
    if _first_child(root, "error") is not None:
        raise InputValidationError("OAI-PMH response contains an <error> element")
    if _first_child(root, "ListRecords") is not None:
        raise InputValidationError(
            "OAI-PMH <ListRecords> responses are not supported; supply a single-record <GetRecord>"
        )
    requests = [child for child in root if _ln(child) == "GetRecord"]
    if len(requests) != 1:
        raise InputValidationError(
            "OAI-PMH response must contain a single <GetRecord> with a JATS/BITS payload"
        )
    records = [c for c in requests[0] if _ln(c) == "record"]
    if len(records) != 1:
        raise InputValidationError(
            f"OAI-PMH <GetRecord> contains {len(records)} <record> elements; "
            "only single-record OAI-PMH documents are supported"
        )
    record = records[0]
    header = _first_child(record, "header")
    if header is not None and (header.get("status") or "").strip().lower() == "deleted":
        raise InputValidationError("OAI-PMH record is marked status='deleted'")
    metadata = [child for child in record if _ln(child) == "metadata"]
    if len(metadata) != 1:
        raise InputValidationError("OAI-PMH <record> requires exactly one <metadata> element")
    payloads = _child_elements(metadata[0])
    if len(payloads) != 1 or _ln(payloads[0]) == "OAI-PMH":
        raise InputValidationError(
            "OAI-PMH <metadata> must contain a single JATS <article> or BITS payload"
        )
    inner = unwrap_jats_tree(payloads[0])
    return ValidatedJatsDocument(
        root=inner.root,
        dialect="oai-pmh",
        book_meta=inner.book_meta,
    )


def unwrap_jats_tree(root: Any) -> ValidatedJatsDocument:
    """Validate and unwrap a parsed XML root into a :class:`ValidatedJatsDocument`.

    Raises :class:`InputValidationError` with a specific message for GROBID TEI,
    Elsevier XML, multi-article sets, multi-part BITS books, invalid OAI-PMH,
    or arbitrary non-JATS XML.
    """
    ln = _ln(root)
    if ln == "TEI":
        raise InputValidationError("GROBID XML is not supported; only JATS XML is supported")
    if ln == "article":
        _validate_article_element(root)
        return ValidatedJatsDocument(root=root, dialect="jats")
    if ln == "pmc-articleset":
        articles = [c for c in _child_elements(root) if _ln(c) == "article"]
        if len(articles) == 1:
            _validate_article_element(articles[0])
            return ValidatedJatsDocument(root=articles[0], dialect="pmc-articleset")
        raise InputValidationError(
            f"PMC articleset contains {len(articles)} <article> documents; "
            "only single-article JATS <article> documents are supported"
        )
    if ln in ("book-part-wrapper", "book-part", "book"):
        part_root, book_meta = _unwrap_bits(root)
        return ValidatedJatsDocument(root=part_root, dialect="bits", book_meta=book_meta)
    if ln == "OAI-PMH":
        return _unwrap_oai_pmh(root)
    raise InputValidationError("XML input must be a JATS <article> document")


def inspect_jats_xml_bytes(file_content: bytes) -> tuple[bool, ValidatedJatsDocument | None]:
    """Parse and unwrap raw XML bytes via the shared hardened parser.

    Returns ``(is_corrupted, ValidatedJatsDocument | None)``.
    Raises :class:`InputValidationError` for well-formed non-JATS XML.
    """
    if len(file_content) > MAX_XML_BYTES:
        return True, None
    try:
        root = parse_xml(file_content)
    except Exception:
        return True, None
    doc = unwrap_jats_tree(root)
    doc.xml_bytes = file_content
    return False, doc


# ---------------------------------------------------------------------------
# Raster image validation & local PMC folder asset loading
# ---------------------------------------------------------------------------


def _detect_safe_raster_format(head: bytes) -> str | None:
    """Return raster format name for allowed image magic bytes, else ``None``.

    Explicitly refuses SVG/XML (``<?xml``, ``<svg``), PDF, HTML, and executables.
    """
    stripped = head.lstrip()
    if stripped.startswith((b"<svg", b"<?xml", b"<!DOCTYPE", b"<html", b"%PDF-")):
        return None
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith((b"II*\x00", b"MM\x00*")):
        return "tiff"
    if head.startswith(b"BM"):
        return "bmp"
    return None


def validate_raster_image_bytes(raw: bytes) -> bytes | None:
    """Validate raster image bytes (magic, size, pixel/frame cap) and normalize TIFF/BMP to PNG.

    Returns safe raster bytes (JPEG/PNG/GIF/WEBP) or ``None`` if refused/unreadable.
    """
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        return None
    fmt = _detect_safe_raster_format(raw[:32])
    if fmt is None:
        return None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw), formats=[fmt.upper()]) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or w * h > MAX_IMAGE_PIXELS:
                logger.warning("Refusing oversized figure image (%dx%d px)", w, h)
                return None
            n_frames = getattr(img, "n_frames", 1)
            if n_frames > MAX_IMAGE_FRAMES:
                logger.warning("Refusing multi-frame figure image (%d frames)", n_frames)
                return None
            # Verify the image header/pixels decode without error.
            if fmt in ("tiff", "bmp"):
                out = io.BytesIO()
                converted = img.convert("RGB") if img.mode not in ("RGB", "RGBA", "L") else img
                converted.save(out, format="PNG")
                png_bytes = out.getvalue()
                return png_bytes if len(png_bytes) <= MAX_IMAGE_BYTES else None
            img.load()
            return raw
    except Exception:
        logger.debug("Skipping unreadable figure asset", exc_info=True)
        return None


def _safe_asset_basename(href: str) -> str | None:
    """Extract a safe basename from a ``<graphic xlink:href>`` value, or ``None``."""
    raw = (href or "").strip()
    if not raw:
        return None
    if ":" in raw or raw.startswith(("/", "\\")):
        return None
    raw = raw.split("#", 1)[0].split("?", 1)[0].replace("\\", "/").strip()
    if not raw or "\x00" in raw:
        return None
    parts = [p for p in raw.split("/") if p]
    if not parts or any(p == ".." for p in parts):
        return None
    base = parts[-1]
    if base in (".", "..") or "/" in base or "\\" in base:
        return None
    return base


def resolve_asset_from_map(assets: dict[str, bytes], href: str) -> bytes | None:
    """Look up a ``<graphic>`` href in an in-memory validated asset map."""
    if not assets or not href:
        return None
    base = _safe_asset_basename(href)
    if base is None:
        return None
    # The bundle indexes both filenames and unique stems. Guessing extensions
    # here would bring back ambiguous stems or substitute an unrelated image.
    return assets.get(base.casefold())


def _open_sibling(path: str, flags: int) -> int:
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))


def load_local_graphic_asset(
    asset_dir: Path,
    href: str,
    *,
    remaining_budget: int,
) -> bytes | None:
    """Safely load one sibling raster image from *asset_dir* for a local PMC folder.

    - Restricts lookup to the basename inside *asset_dir* (never traverses).
    - Refuses symlinks and resolved paths outside *asset_dir*.
    - Enforces per-image and aggregate byte limits, magic bytes, and pixel caps.
    """
    if remaining_budget <= 0:
        return None
    base = _safe_asset_basename(href)
    if base is None:
        return None
    try:
        resolved_dir = asset_dir.resolve(strict=True)
    except OSError:
        return None
    if not resolved_dir.is_dir():
        return None

    candidates: list[str] = [base]
    if "." in base and file_extension_of(base) not in _RASTER_EXTENSIONS:
        return None
    if "." not in base:
        candidates.extend(f"{base}{ext}" for ext in _RASTER_EXTENSIONS)

    max_read = min(MAX_IMAGE_BYTES, remaining_budget)
    for name in candidates:
        cand = resolved_dir / name
        try:
            if cand.is_symlink() or not cand.is_file():
                continue
            if cand.resolve(strict=True).parent != resolved_dir:
                continue
            with open(cand, "rb", opener=_open_sibling) as fh:
                info = os.fstat(fh.fileno())
                if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= max_read:
                    continue
                raw = fh.read(max_read + 1)
            if len(raw) > max_read:
                continue
        except OSError:
            continue
        validated = validate_raster_image_bytes(raw)
        if validated is not None and len(validated) <= remaining_budget:
            return validated
    return None


# ---------------------------------------------------------------------------
# Supplement discovery for local PMC per-article folders
# ---------------------------------------------------------------------------

_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


def declared_supplement_basenames_from_tree(root: Any) -> set[str]:
    """Return case-folded basenames declared by ``<supplementary-material>`` / ``<media>``."""
    names: set[str] = set()
    for el in root.iter():
        if not isinstance(getattr(el, "tag", None), str):
            continue
        ln = _ln(el)
        if ln == "supplementary-material":
            hrefs = [el.get(_XLINK_HREF) or el.get("href") or ""]
            for desc in el.iter():
                if isinstance(getattr(desc, "tag", None), str) and _ln(desc) in (
                    "media",
                    "inline-supplementary-material",
                ):
                    hrefs.append(desc.get(_XLINK_HREF) or desc.get("href") or "")
            for href in hrefs:
                if base := _safe_asset_basename(href):
                    names.add(base.casefold())
        elif ln == "inline-supplementary-material":
            href = el.get(_XLINK_HREF) or el.get("href") or ""
            if base := _safe_asset_basename(href):
                names.add(base.casefold())
    return names


def xml_declared_supplement_names(xml_path: Path) -> set[str]:
    """Read a local JATS XML file (bounded) and return its declared supplement basenames."""
    try:
        if xml_path.is_symlink() or not xml_path.is_file():
            return set()
        with open(xml_path, "rb", opener=_open_sibling) as handle:
            data = handle.read(MAX_XML_BYTES + 1)
        corrupted, doc = inspect_jats_xml_bytes(data)
    except Exception:
        return set()
    if corrupted or doc is None:
        return set()
    return declared_supplement_basenames_from_tree(doc.root)


def filter_declared_supplements(files: Iterable[Path]) -> list[Path]:
    """Drop sibling files in a directory that a local JATS XML declares as supplements.

    Prevents ``bibr chew PMC_folder/`` from queuing ``S1_Table.docx`` or
    ``S2_Appendix.pdf`` as independent papers while never dropping the article's
    own same-stem companion PDF.
    """
    file_list = list(files)
    if len(file_list) < 2:
        return file_list

    by_dir: dict[Path, list[Path]] = {}
    for p in file_list:
        try:
            parent = p.parent.resolve()
        except OSError:
            parent = p.parent
        by_dir.setdefault(parent, []).append(p)

    skip: set[Path] = set()
    for _parent, members in by_dir.items():
        xmls = [m for m in members if file_extension_of(m) in JATS_XML_EXTENSIONS]
        if not xmls:
            continue
        xml_stems = {m.stem.casefold() for m in xmls}
        supp_names: set[str] = set()
        for xml_path in xmls:
            supp_names.update(xml_declared_supplement_names(xml_path))
        if not supp_names:
            continue
        for m in members:
            if m in xmls:
                continue
            # Never hide a same-stem companion PDF from JATS+PDF pairing.
            if m.suffix.lower() == ".pdf" and m.stem.casefold() in xml_stems:
                continue
            if m.name.casefold() in supp_names:
                skip.add(m)
    if not skip:
        return file_list
    return [p for p in file_list if p not in skip]


# ---------------------------------------------------------------------------
# Safe archive member path normalization & bounded gzip reader
# ---------------------------------------------------------------------------


def _normalize_archive_member_path(name: str) -> str | None:
    """Return a clean normalized POSIX relative path, or ``None`` if unsafe."""
    if not name or "\x00" in name:
        return None
    if "\\" in name or name.startswith("/"):
        return None
    # Reject Windows drive letters like "C:foo" or "C:/foo".
    if len(name) >= 2 and name[1] == ":" and name[0].isalpha():
        return None
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return posixpath.join(*parts)


def _is_macos_metadata_member(norm_path: str) -> bool:
    parts = norm_path.split("/")
    return parts[0] == "__MACOSX" or parts[-1].startswith("._")


def _is_nested_archive_name(norm_path: str) -> bool:
    low = norm_path.lower()
    if low.endswith((".tar.gz", ".tar.bz2", ".tar.xz")):
        return True
    return PurePosixPath(low).suffix in _NESTED_ARCHIVE_EXTENSIONS


def _gunzip_bounded(data: bytes) -> bytes:
    """Decompress a gzip stream with strict real-byte and compression-ratio bounds.

    Counts ALL decompressed bytes (including tar headers, padding, skipped
    members, and concatenated gzip streams) and aborts immediately on overflow.
    """
    if len(data) > MAX_ARCHIVE_COMPRESSED_BYTES:
        raise ArchiveSecurityError("Archive exceeds compressed size limit")
    if not data.startswith(b"\x1f\x8b"):
        raise ArchiveSecurityError("Not a gzip stream")

    out = bytearray()
    remaining = memoryview(data)
    streams = 0
    try:
        while remaining:
            if streams and bytes(remaining[:2]) != b"\x1f\x8b":
                if any(remaining):
                    raise ArchiveSecurityError("Unexpected trailing data after gzip stream")
                break
            streams += 1
            if streams > MAX_ARCHIVE_ENTRIES:
                raise ArchiveSecurityError("Too many concatenated gzip streams")
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            pos = 0
            chunk_in = 65_536
            while pos < len(remaining) and not decomp.eof:
                piece = remaining[pos : pos + chunk_in]
                pos += len(piece)
                max_more = MAX_ARCHIVE_TOTAL_UNCOMPRESSED - len(out) + 1
                produced = decomp.decompress(piece, max_more)
                out.extend(produced)
                if len(out) > MAX_ARCHIVE_TOTAL_UNCOMPRESSED:
                    raise ArchiveSecurityError("Gzip archive exceeds decompressed size limit")
            if not decomp.eof:
                raise ArchiveSecurityError("Truncated gzip stream")
            consumed = pos - len(decomp.unused_data)
            if consumed <= 0:
                raise ArchiveSecurityError("Invalid gzip stream progression")
            remaining = remaining[consumed:]
    except zlib.error as exc:
        raise ArchiveSecurityError(f"Invalid gzip stream: {exc}") from exc

    if len(out) > max(1024 * 1024, (len(data) - len(remaining)) * MAX_ARCHIVE_COMPRESSION_RATIO):
        raise ArchiveSecurityError("Gzip archive exceeds compression ratio limit")
    return bytes(out)


def _assemble_bundle_document(
    member_bytes: dict[str, bytes],
) -> ValidatedJatsDocument:
    """Select the single primary JATS/BITS XML, validated images, and optional companion PDF."""
    xml_candidates: list[tuple[str, bytes]] = []
    for norm_path, raw in sorted(member_bytes.items()):
        if file_extension_of(norm_path) in JATS_XML_EXTENSIONS:
            xml_candidates.append((norm_path, raw))

    if not xml_candidates:
        raise InputValidationError(
            "Archive does not contain a JATS/BITS XML document (.xml, .nxml, or .jats)"
        )

    valid_docs: list[tuple[str, ValidatedJatsDocument]] = []
    first_error: InputValidationError | None = None
    for norm_path, raw in xml_candidates:
        try:
            corrupted, doc = inspect_jats_xml_bytes(raw)
        except InputValidationError as exc:
            if first_error is None:
                first_error = exc
            continue
        if not corrupted and doc is not None and _child_elements(doc.root):
            if valid_docs:
                raise _AmbiguousBundleError(
                    "Archive contains multiple JATS/BITS XML documents. Only single-article bundles are supported."
                )
            doc.source_xml_name = norm_path
            valid_docs.append((norm_path, doc))

    if len(valid_docs) == 0:
        if first_error is not None:
            raise first_error
        raise InputValidationError("Archive does not contain a valid JATS/BITS XML document")
    primary_path, doc = valid_docs[0]
    supp_names = declared_supplement_basenames_from_tree(doc.root)

    # Validate raster images up to aggregate budget.
    assets: dict[str, bytes] = {}
    ambiguous_names: set[str] = set()
    agg_image_bytes = 0
    pdf_candidates: list[tuple[str, bytes]] = []

    for norm_path, raw in sorted(member_bytes.items()):
        if norm_path == primary_path:
            continue
        ext = file_extension_of(norm_path)
        base_cf = PurePosixPath(norm_path).name.casefold()
        if ext == ".pdf":
            if len(raw) <= MAX_PDF_BYTES and base_cf not in supp_names:
                pdf_candidates.append((norm_path, raw))
            continue
        if ext in _RASTER_EXTENSIONS:
            if agg_image_bytes >= MAX_AGGREGATE_IMAGE_BYTES or len(raw) > MAX_IMAGE_BYTES:
                continue
            validated = validate_raster_image_bytes(raw)
            if (
                validated is not None
                and agg_image_bytes + len(validated) <= MAX_AGGREGATE_IMAGE_BYTES
            ):
                agg_image_bytes += len(validated)
                for key in {base_cf, PurePosixPath(norm_path).stem.casefold()}:
                    if key in assets:
                        ambiguous_names.add(key)
                    assets[key] = validated

    for key in ambiguous_names:
        assets.pop(key, None)
    doc.assets = assets

    # Pick companion PDF: prefer same stem as the primary XML, else sole non-supplement PDF.
    if pdf_candidates:
        primary_stem = PurePosixPath(primary_path).stem.casefold()
        matching = [
            pair
            for pair in pdf_candidates
            if PurePosixPath(pair[0]).stem.casefold() == primary_stem
        ]
        candidates = matching or pdf_candidates
        if len(candidates) == 1:
            pdf_name, pdf_raw = candidates[0]
            if pdf_raw.startswith(b"%PDF-") or b"%PDF-" in pdf_raw[:1024]:
                doc.companion_pdf_name = pdf_name
                doc.companion_pdf_bytes = pdf_raw

    return doc


def inspect_jats_tar_gz_bundle(
    file_content: bytes,
) -> tuple[bool, ValidatedJatsDocument | None]:
    """Inspect a ``.tar.gz``/``.tgz`` PMC bundle in memory with strict safety caps.

    Returns ``(is_corrupted, ValidatedJatsDocument | None)``.
    Raises :class:`InputValidationError` when the archive is valid tar.gz but
    does not hold a single JATS/BITS article.
    """
    try:
        tar_bytes = _gunzip_bounded(file_content)
    except ArchiveSecurityError as exc:
        logger.warning("Refused unsafe tar.gz bundle: %s", exc)
        return True, None

    member_bytes: dict[str, bytes] = {}
    seen_paths: set[str] = set()
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
            for index, info in enumerate(tf):
                if index >= MAX_ARCHIVE_ENTRIES or info.size < 0:
                    return True, None
                if info.issym() or info.islnk() or info.isdev() or info.isfifo() or info.issparse():
                    logger.warning("Refusing special/link tar member: %r", info.name)
                    return True, None
                if info.isdir() and info.name in (".", "./"):
                    continue
                norm = _normalize_archive_member_path(info.name)
                if norm is None:
                    logger.warning("Refusing unsafe tar member path: %r", info.name)
                    return True, None
                if info.isdir():
                    continue
                if not info.isreg():
                    logger.warning("Refusing non-regular tar member: %r", info.name)
                    return True, None
                if _is_macos_metadata_member(norm):
                    continue
                norm_cf = norm.casefold()
                if norm_cf in seen_paths:
                    logger.warning("Refusing duplicate/colliding tar member path: %r", norm)
                    return True, None
                seen_paths.add(norm_cf)
                if _is_nested_archive_name(norm):
                    logger.warning("Refusing nested archive inside tar bundle: %r", norm)
                    return True, None
                ext = file_extension_of(norm)
                if (
                    ext not in JATS_XML_EXTENSIONS
                    and ext != ".pdf"
                    and ext not in _RASTER_EXTENSIONS
                ):
                    continue
                cap = (
                    MAX_XML_BYTES
                    if ext in JATS_XML_EXTENSIONS
                    else MAX_PDF_BYTES
                    if ext == ".pdf"
                    else MAX_IMAGE_BYTES
                )
                if info.size > cap:
                    if ext in JATS_XML_EXTENSIONS:
                        return True, None
                    continue
                extracted = tf.extractfile(info)
                if extracted is None:
                    continue
                data = extracted.read(cap + 1)
                if len(data) > cap:
                    return True, None
                member_bytes[norm] = data
    except (tarfile.TarError, OSError, EOFError, ValueError, RecursionError, OverflowError) as exc:
        logger.warning("tar.gz bundle unreadable: %s", exc)
        return True, None

    return False, _assemble_bundle_document(member_bytes)


def try_inspect_jats_zip_bundle(
    file_content: bytes,
) -> tuple[bool, bool, bool, ValidatedJatsDocument | None]:
    """Narrowly inspect a ``.zip`` to see if it is a safe PMC JATS bundle.

    Returns ``(is_jats_zip, is_corrupted, is_encrypted, ValidatedJatsDocument | None)``.
    When ``is_jats_zip`` is ``False``, the caller MUST fall through to the normal
    ``UnsupportedFileType.ZIP`` refusal so generic ``.zip``, DOCX, ePub, and
    ``.bibr`` archives under ``.zip`` stay rejected.
    """
    if len(file_content) > MAX_ARCHIVE_COMPRESSED_BYTES:
        return False, False, False, None
    try:
        with zipfile.ZipFile(io.BytesIO(file_content)) as zf:
            entries = zf.infolist()
            if not entries or len(entries) > MAX_ARCHIVE_ENTRIES:
                return False, False, False, None
            names_raw = [info.filename for info in entries]
            names_set = set(names_raw)

            # Never treat DOCX, ePub, or .bibr containers renamed to .zip as JATS bundles.
            if "word/document.xml" in names_set or "manifest.json" in names_set:
                return False, False, False, None
            if "mimetype" in names_set:
                try:
                    mime_raw = read_zip_member_capped(zf, "mimetype", max_bytes=64).strip()
                    if mime_raw == b"application/epub+zip":
                        return False, False, False, None
                except (ZipExpansionLimitError, RuntimeError, zipfile.BadZipFile, zlib.error):
                    pass

            # Must look like it contains at least one JATS/BITS XML candidate before
            # claiming this ZIP as a JATS bundle.
            has_xml_candidate = any(
                not info.is_dir()
                and not _is_macos_metadata_member(
                    _normalize_archive_member_path(info.filename) or ""
                )
                and file_extension_of(info.filename) in JATS_XML_EXTENSIONS
                for info in entries
            )
            if not has_xml_candidate:
                return False, False, False, None

            # From here on it claims to be a JATS ZIP: enforce every security bound.
            if any(info.flag_bits & 0x1 for info in entries):
                return True, False, True, None
            if not only_standard_methods(zf):
                logger.warning("JATS ZIP uses unsupported compression method")
                return True, True, False, None
            total_declared = sum(info.file_size for info in entries)
            total_compressed = max(sum(info.compress_size for info in entries), 1)
            if total_declared > MAX_ARCHIVE_TOTAL_UNCOMPRESSED or (
                total_declared / total_compressed > MAX_ARCHIVE_COMPRESSION_RATIO
                and total_declared > 1024 * 1024
            ):
                logger.warning("JATS ZIP exceeds declared expansion/ratio bounds")
                return True, True, False, None

            member_bytes: dict[str, bytes] = {}
            seen_paths: set[str] = set()
            real_total = 0

            for info in entries:
                # Reject UNIX symlinks / devices / FIFOs encoded in external_attr.
                unix_mode = info.external_attr >> 16
                file_mode_type = unix_mode & 0o170000
                if file_mode_type not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG):
                    logger.warning("Refusing symlink/special ZIP member: %r", info.filename)
                    return True, True, False, None
                norm = _normalize_archive_member_path(info.orig_filename)
                if norm is None:
                    logger.warning("Refusing unsafe ZIP member path: %r", info.filename)
                    return True, True, False, None
                if info.is_dir():
                    continue
                if _is_macos_metadata_member(norm):
                    continue
                norm_cf = norm.casefold()
                if norm_cf in seen_paths:
                    logger.warning("Refusing duplicate/colliding ZIP member path: %r", norm)
                    return True, True, False, None
                seen_paths.add(norm_cf)
                if _is_nested_archive_name(norm):
                    logger.warning("Refusing nested archive inside ZIP bundle: %r", norm)
                    return True, True, False, None

                ext = file_extension_of(norm)
                if (
                    ext not in JATS_XML_EXTENSIONS
                    and ext != ".pdf"
                    and ext not in _RASTER_EXTENSIONS
                ):
                    continue
                cap = (
                    MAX_XML_BYTES
                    if ext in JATS_XML_EXTENSIONS
                    else MAX_PDF_BYTES
                    if ext == ".pdf"
                    else MAX_IMAGE_BYTES
                )
                remaining = MAX_ARCHIVE_TOTAL_UNCOMPRESSED - real_total
                if remaining <= 0:
                    return True, True, False, None
                try:
                    data = read_zip_member_capped(zf, info.filename, max_bytes=min(cap, remaining))
                except ZipExpansionLimitError:
                    return True, True, False, None
                real_total += len(data)
                if (
                    real_total / max(len(file_content), 1) > MAX_ARCHIVE_COMPRESSION_RATIO
                    and real_total > 1024 * 1024
                ):
                    return True, True, False, None
                member_bytes[norm] = data
    except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, ValueError, zlib.error):
        return False, False, False, None

    try:
        doc = _assemble_bundle_document(member_bytes)
    except _AmbiguousBundleError:
        raise
    except InputValidationError:
        # Contains non-JATS XML (e.g. a generic XML ZIP): treat as generic unsupported .zip.
        return False, False, False, None
    return True, False, False, doc


def is_jats_zip_path(path: Path) -> bool:
    """Qualify an explicitly listed ZIP before admitting it to batch processing."""
    if file_extension_of(path) != ".zip":
        return False
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_ARCHIVE_COMPRESSED_BYTES + 1)
        _, _, _, doc = try_inspect_jats_zip_bundle(data)
        return doc is not None
    except (OSError, InputValidationError):
        return False

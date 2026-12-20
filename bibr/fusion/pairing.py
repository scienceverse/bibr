"""Companion PDF discovery and stem-matched pairing for JATS+PDF fusion.

When a batch or directory contains both a JATS XML file (``paper.xml``) and a
sibling PDF sharing the same directory and normalized stem (``paper.pdf``),
:func:`pair_companion_pdfs` collapses the pair into a single JATS input with
``companion_pdf = paper.pdf`` so:

* the paper is processed once (no duplicate OCR + LLM spend on the PDF);
* ``bibr chew dir/`` does not abort with a stem-collision error; and
* ``bibr batch dir/`` keeps ``paper_id = "paper"`` cleanly instead of hashing
  both siblings into ``paper-<sha1>.json`` and ``paper-<sha2>.json``.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from pathlib import Path

from bibr.input.validate import is_jats_xml_head

_SNIFF_HEAD_BYTES = 8192


def _stem_key(stem: str) -> str:
    """Case- and NFC/NFD-normalized filename stem matching ``bibr.batch.manifest.id_key``."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", stem).casefold())


def _parent_key(path: Path) -> Path:
    try:
        return path.parent.resolve()
    except OSError:
        return path.parent


def is_jats_xml_path(path: Path) -> bool:
    """Return True if the first 8 KiB of a ``.xml`` file establish a JATS root."""
    if path.suffix.lower() != ".xml":
        return False
    try:
        with path.open("rb") as handle:
            # One extra byte distinguishes a complete document from a prefix.
            head = handle.read(_SNIFF_HEAD_BYTES + 1)
    except OSError:
        return False
    return is_jats_xml_head(head[:_SNIFF_HEAD_BYTES], complete=len(head) <= _SNIFF_HEAD_BYTES)


def pair_companion_pdfs(
    files: Sequence[Path],
    *,
    auto_pair: bool = True,
) -> tuple[list[Path], dict[Path, Path]]:
    """Pair same-directory, same-stem JATS ``.xml`` and ``.pdf`` siblings.

    Returns ``(primary_files, companion_map)`` where ``primary_files`` preserves
    deterministic input order with paired ``.pdf`` files removed, and
    ``companion_map[xml_path] = pdf_path`` records every paired companion.

    When ``auto_pair`` is ``False``, returns ``(list(files), {})`` unchanged.
    Ambiguous names, missing files and uncertain XML roots stay separate.
    Full validation of large XML files happens later in the pipeline.
    """
    file_list = list(files)
    if not auto_pair or len(file_list) < 2:
        return file_list, {}

    xml_by_key: dict[tuple[Path, str], list[Path]] = {}
    pdf_by_key: dict[tuple[Path, str], list[Path]] = {}
    for p in file_list:
        ext = p.suffix.lower()
        if ext == ".xml":
            xml_by_key.setdefault((_parent_key(p), _stem_key(p.stem)), []).append(p)
        elif ext == ".pdf":
            pdf_by_key.setdefault((_parent_key(p), _stem_key(p.stem)), []).append(p)

    companion_map: dict[Path, Path] = {}
    consumed_pdfs: set[Path] = set()
    for key, xmls in xml_by_key.items():
        pdfs = pdf_by_key.get(key)
        if not pdfs or len(xmls) != 1 or len(pdfs) != 1:
            continue
        xml_path = xmls[0]
        pdf_path = pdfs[0]
        # An explicit list can include missing files and directories.
        # Keep their own failure slots instead of losing them to a pair.
        try:
            if not xml_path.is_file() or not pdf_path.is_file():
                continue
        except OSError:
            continue
        if is_jats_xml_path(xml_path):
            companion_map[xml_path] = pdf_path
            consumed_pdfs.add(pdf_path)

    if not consumed_pdfs:
        return file_list, {}

    primary = [p for p in file_list if p not in consumed_pdfs]
    return primary, companion_map

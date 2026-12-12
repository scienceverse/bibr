"""Lightweight multi-process PDFium worker pool for concurrent ``bibr serve`` requests.

``bibr serve`` runs a single inference worker process so GPU models are loaded
once in VRAM. Within one process, PDFium's C library requires a process-wide
lock (``pdfium_lock``), which otherwise serializes page rasterization and
``inspect_pdf`` across concurrent HTTP requests even when the GPU has plenty
of headroom.

This pool spawns 2–4 tiny worker processes (importing only ``pypdfium2``,
``PIL``, and ``bibr.ocr.*`` — no ``onnxruntime`` or ``torch``), giving each
concurrent request an isolated PDFium C context with zero GPU memory cost.

Disabled by default for single-document CLI calls (``bibr chew``); activated by
``bibr serve`` worker startup via :func:`start_pdfium_pool` (override worker
count with ``BIBR_PDFIUM_POOL_WORKERS``, ``0`` disables).
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextlib
import logging
import multiprocessing
import os
import threading
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

_POOL_LOCK = threading.Lock()
_POOL: concurrent.futures.ProcessPoolExecutor | None = None
_POOL_WORKERS: int = 0
_ATEXIT_REGISTERED = False


def _default_serve_pool_workers() -> int:
    raw = os.environ.get("BIBR_PDFIUM_POOL_WORKERS", "").strip().lower()
    if raw:
        if raw in {"0", "off", "false", "no"}:
            return 0
        try:
            return max(0, min(8, int(raw)))
        except ValueError:
            return 0
    cpus = os.cpu_count() or 4
    if cpus < 4:
        return 0
    return min(4, max(2, cpus // 4))


def start_pdfium_pool(workers: int | None = None) -> int:
    """Start (or reuse) the process-wide PDFium helper pool. Returns active worker count."""
    global _POOL, _POOL_WORKERS, _ATEXIT_REGISTERED
    n = _default_serve_pool_workers() if workers is None else max(0, int(workers))
    if n <= 0:
        return 0
    with _POOL_LOCK:
        if _POOL is not None:
            return _POOL_WORKERS
        try:
            ctx = multiprocessing.get_context("spawn")
            _POOL = concurrent.futures.ProcessPoolExecutor(max_workers=n, mp_context=ctx)
            _POOL_WORKERS = n
            if not _ATEXIT_REGISTERED:
                atexit.register(shutdown_pdfium_pool)
                _ATEXIT_REGISTERED = True
            logger.info("PDFium worker pool ready (%d lightweight spawn workers)", n)
            return n
        except Exception:  # noqa: BLE001 — degrade gracefully to in-process PDFium
            logger.warning(
                "Failed to start PDFium worker pool; using in-process PDFium", exc_info=True
            )
            _POOL = None
            _POOL_WORKERS = 0
            return 0


def shutdown_pdfium_pool() -> None:
    """Tear down the PDFium worker pool cleanly."""
    global _POOL, _POOL_WORKERS
    with _POOL_LOCK:
        pool = _POOL
        _POOL = None
        _POOL_WORKERS = 0
    if pool is not None:
        with contextlib.suppress(Exception):
            pool.shutdown(wait=False, cancel_futures=True)


def pdfium_pool_active() -> bool:
    """True when the multi-process PDFium pool is running."""
    return _POOL is not None


def _get_pool() -> concurrent.futures.ProcessPoolExecutor | None:
    return _POOL


def _worker_render_pages(
    pdf_bytes: bytes,
    dpi: int,
    start_page: int | None,
    end_page: int | None,
    max_render_pixels: int,
    max_render_dimension: int,
    min_dpi: int,
) -> tuple[list[tuple[int, int, int, str, bytes]], list[tuple[int, int]]]:
    """Render PDF pages inside a PDFium helper worker and return raw pixel payloads."""
    from bibr.ocr.image_utils import iter_pdf_pages_with_index

    reduced: list[tuple[int, int]] = []
    out: list[tuple[int, int, int, str, bytes]] = []
    for page_idx, img in iter_pdf_pages_with_index(
        pdf_bytes,
        dpi,
        start_page,
        end_page,
        max_render_pixels,
        max_render_dimension,
        min_dpi=min_dpi,
        on_reduced_dpi=lambda p, d: reduced.append((p, d)),
    ):
        rgb = img if img.mode == "RGB" else img.convert("RGB")
        w, h = rgb.size
        out.append((page_idx, w, h, rgb.mode, rgb.tobytes()))
    return out, reduced


def _worker_inspect_pdf(
    pdf_bytes: bytes,
    layout_results: list[list[dict[str, Any]]],
    inspect_kwargs: dict[str, Any],
    text_layer_cfg: tuple[list[int] | None, float, bool] | None,
) -> tuple[Any, Any]:
    """Run ``inspect_pdf`` (and optional ``TextLayerStream``) inside a PDFium helper worker."""
    from bibr.ocr.pdf_inspection import inspect_pdf

    stream = None
    if text_layer_cfg is not None:
        from bibr.ocr.text_layer import TextLayerStream

        page_indices, min_printable_ratio, read_ocr_layer = text_layer_cfg
        stream = TextLayerStream(
            page_indices,
            min_printable_ratio=min_printable_ratio,
            read_ocr_layer=read_ocr_layer,
        )
        inspect_kwargs = {**inspect_kwargs, "text_layer": stream}

    inspection = inspect_pdf(pdf_bytes, layout_results, **inspect_kwargs)
    read = stream.finish(inspection.layout_results) if stream is not None else None
    return inspection, read


async def render_pdf_pages_in_pool(
    pdf_bytes: bytes,
    *,
    dpi: int,
    start_page: int | None,
    end_page: int | None,
    max_render_pixels: int,
    max_render_dimension: int,
    min_dpi: int,
) -> tuple[list[tuple[int, Image.Image]], list[tuple[int, int]]] | None:
    """Render pages via the PDFium helper pool, or return ``None`` if pool unavailable/broken."""
    pool = _get_pool()
    if pool is None:
        return None
    loop = asyncio.get_running_loop()
    try:
        raw_pages, reduced = await loop.run_in_executor(
            pool,
            _worker_render_pages,
            pdf_bytes,
            dpi,
            start_page,
            end_page,
            max_render_pixels,
            max_render_dimension,
            min_dpi,
        )
    except concurrent.futures.process.BrokenProcessPool:
        logger.warning("PDFium worker pool broke during render; falling back to in-process PDFium")
        shutdown_pdfium_pool()
        return None
    pages = [
        (page_idx, Image.frombytes(mode, (w, h), data)) for page_idx, w, h, mode, data in raw_pages
    ]
    return pages, reduced


async def inspect_pdf_in_pool(
    pdf_bytes: bytes,
    layout_results: list[list[dict[str, Any]]],
    *,
    inspect_kwargs: dict[str, Any],
    text_layer_cfg: tuple[list[int] | None, float, bool] | None = None,
) -> tuple[Any, Any] | None:
    """Run ``inspect_pdf`` (+ optional text-layer read) in the PDFium pool, or ``None`` if inactive."""
    pool = _get_pool()
    if pool is None:
        return None
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            pool,
            _worker_inspect_pdf,
            pdf_bytes,
            layout_results,
            inspect_kwargs,
            text_layer_cfg,
        )
    except concurrent.futures.process.BrokenProcessPool:
        logger.warning(
            "PDFium worker pool broke during inspect_pdf; falling back to in-process PDFium"
        )
        shutdown_pdfium_pool()
        return None

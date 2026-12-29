"""Lightweight multi-process PDFium worker pool for concurrent ``bibr serve`` requests.

``bibr serve`` runs a single inference worker process so GPU models are loaded
once in VRAM. Within one process, PDFium's C library requires a process-wide
lock (``pdfium_lock``), which otherwise serializes page rasterization and
``inspect_pdf`` across concurrent HTTP requests even when the GPU has plenty
of headroom.

Each worker has an isolated PDFium context and uses PyArrow's LZ4 codec
for large rendered pages. Workers do not load inference models.

Disabled by default for single-document CLI calls (``bibr chew``); activated by
``bibr serve`` worker startup via :func:`start_pdfium_pool` (override worker
count with ``BIBR_PDFIUM_POOL_WORKERS``, ``0`` disables).
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextlib
import gc
import logging
import multiprocessing
import os
import threading
from functools import lru_cache
from typing import TYPE_CHECKING, Any, NamedTuple

from PIL import Image

if TYPE_CHECKING:
    from bibr.ocr.types import InspectionOptions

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


def _initialize_worker() -> None:
    # Each page allocates thousands of short-lived glyph tuples. Let
    # reference counting retire them before scanning for cycles. Only
    # change the spawned PDF worker, never the application process.
    young, middle, old = gc.get_threshold()
    if 0 < young < 35_000:
        gc.set_threshold(35_000, middle, old)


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
            _POOL = concurrent.futures.ProcessPoolExecutor(
                max_workers=n, mp_context=ctx, initializer=_initialize_worker
            )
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


class _PagePixels(NamedTuple):
    width: int
    height: int
    data: bytes
    compressed: bool


@lru_cache(maxsize=1)
def _page_codec():
    import pyarrow as pa

    return pa.Codec("lz4_raw") if pa.Codec.is_available("lz4_raw") else None


def _pack_bitmap(bitmap) -> _PagePixels:
    """Encode the packed PDFium RGB buffer while the page is still open."""
    w, h = bitmap.width, bitmap.height
    if bitmap.mode == "RGB" and bitmap.stride == w * 3:
        pixels = memoryview(bitmap.buffer).cast("B")[: w * h * 3]
    else:
        pixels = bitmap.to_pil().convert("RGB").tobytes()
    # Avoid sending megabytes of white space through the process pool pipe.
    # Keep raw bytes for small pages and incompressible scans.
    if len(pixels) >= 64 * 1024 and (codec := _page_codec()) is not None:
        packed = codec.compress(pixels, asbytes=True)
        if len(packed) < len(pixels):
            return _PagePixels(w, h, packed, True)
    return _PagePixels(w, h, bytes(pixels), False)


def _unpack_pages(raw_pages: list[tuple[int, _PagePixels]]) -> list[tuple[int, Image.Image]]:
    codec = _page_codec()
    pages: list[tuple[int, Image.Image]] = []
    # Pop from a reversed copy or clear slots as we decode so compressed payloads
    # are released progressively instead of holding all raw + decoded pages at once.
    for i in range(len(raw_pages)):
        index, (width, height, data, compressed) = raw_pages[i]
        raw_pages[i] = None  # type: ignore[call-overload]
        if compressed:
            assert codec is not None
            data = codec.decompress(data, width * height * 3)
        pages.append((index, Image.frombytes("RGB", (width, height), data)))
    return pages


def _worker_render_pages(
    pdf_bytes: bytes,
    dpi: int,
    start_page: int | None,
    end_page: int | None,
    max_render_pixels: int,
    max_render_dimension: int,
    min_dpi: int,
) -> tuple[list[tuple[int, _PagePixels]], list[tuple[int, int]]]:
    """Render PDF pages inside a PDFium helper worker and return lossless RGB payloads."""
    from bibr.ocr.image_utils import iter_pdf_pages_with_index

    reduced: list[tuple[int, int]] = []
    pages = iter_pdf_pages_with_index(
        pdf_bytes,
        dpi,
        start_page,
        end_page,
        max_render_pixels,
        max_render_dimension,
        min_dpi=min_dpi,
        on_reduced_dpi=lambda p, d: reduced.append((p, d)),
        _map_bitmap=_pack_bitmap,
    )
    return list(pages), reduced


def _worker_inspect_pdf(
    pdf_bytes: bytes,
    layout_results: list[list[dict[str, Any]]],
    inspect_kwargs: InspectionOptions,
    text_layer_cfg: tuple[list[int] | None, float, bool, bool] | None,
) -> tuple[Any, Any]:
    """Run ``inspect_pdf`` (and optional ``TextLayerStream``) inside a PDFium helper worker."""
    from bibr.ocr.pdf_inspection import inspect_pdf

    stream = None
    if text_layer_cfg is not None:
        from bibr.ocr.text_layer import TextLayerStream

        page_indices, min_printable_ratio, read_ocr_layer, captions_only = text_layer_cfg
        stream = TextLayerStream(
            page_indices,
            min_printable_ratio=min_printable_ratio,
            read_ocr_layer=read_ocr_layer,
            captions_only=captions_only,
        )

    inspection = inspect_pdf(pdf_bytes, layout_results, text_layer=stream, **inspect_kwargs)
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
    # Decoding a whole paper on the event loop stalls other requests' GPU submissions.
    pages = await asyncio.to_thread(_unpack_pages, raw_pages)
    return pages, reduced


async def inspect_pdf_in_pool(
    pdf_bytes: bytes,
    layout_results: list[list[dict[str, Any]]],
    *,
    inspect_kwargs: InspectionOptions,
    text_layer_cfg: tuple[list[int] | None, float, bool, bool] | None = None,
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

"""Local Gradio demo for bibr.

Runs the bibr pipeline in-process: no separate API server. With nothing
configured it runs in standard mode (local models only, no LLM, PDFs read from
their text layer); ``bibr demo --help`` lists the options.
"""

import asyncio
import contextvars
import copy
import functools
import io
import json
import logging
import os
import re
import tempfile
import threading
import time
import traceback
import zipfile
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from html import escape as _esc
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, Protocol, TypedDict
from urllib.parse import quote

import gradio as gr

from bibr.input.supported_files import SUPPORTED_EXTENSIONS, file_extension_of, file_stem_of
from bibr.pipeline.context import MemoryMode, RefParseStrategy

if TYPE_CHECKING:
    from bibr.local.pipeline import LocalPipeline

logger = logging.getLogger(__name__)

_DEFAULT_MAX_FILE_SIZE_MB = 10
_DEFAULT_MAX_PAGES = 0
_DEFAULT_QUEUE_MAX_SIZE = 0
_DEFAULT_ZEROGPU_DURATION = 60

# Uploaded papers and the downloads made from them are deleted once they are
# this old, and all of them when the server stops.
_DEFAULT_CACHE_TTL_SECONDS = 3600
# Gradio looks for files to delete this often (or every TTL, when that is
# shorter), so a file lives at most its TTL plus this long.
_CACHE_SWEEP_SECONDS = 300

_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_BOOL_FALSE = frozenset({"", "0", "false", "no", "off"})
_WARMUP_BACKGROUND = frozenset({"background", "bg", "async"})
_PUBLIC_NOTICE_TRUE = _BOOL_TRUE | {"default"}
_PUBLIC_NOTICE_FALSE = _BOOL_FALSE

_DEFAULT_PUBLIC_NOTICE_MD = (
    "**Public server.** Do not upload confidential papers, unpublished manuscripts "
    "or peer-review files."
)

_ALLOWED_EXTENSIONS: list[str] = sorted(SUPPORTED_EXTENSIONS)

# The formats as a reader names them, for the page and its messages.
_FORMATS_TEXT = "PDF, Word (.docx), JATS XML, HTML or ePub"

_ISSUES_URL = "https://github.com/scienceverse/bibr/issues"
_DEMO_GUIDE_URL = "https://bibr.org/guides/demo/"

_COLAB_URL = (
    "https://colab.research.google.com/github/scienceverse/bibr/blob/main/"
    "notebooks/colab_quickstart.ipynb"
)

DEMO_CSS = resources.files("bibr.demo").joinpath("demo.css").read_text(encoding="utf-8")

DEMO_JS = """\
() => {
    function syncControls() {
        // Gradio recreates the file picker when a file is cleared. Prefer
        // its translated button text to a mismatched aria-label, retaining
        // the fallback when the target only contains an icon.
        const upload = document.querySelector('.bibr-drop button.upload-container[aria-label]');
        if (upload?.innerText.trim()) upload.removeAttribute('aria-label');

        const search = document.querySelector('.bibr-table .search-input[title]:not([aria-label])');
        if (search?.title) search.setAttribute('aria-label', search.title);
        document.querySelectorAll('.gradio-container footer button img[alt]:not([alt=""])').forEach(icon => {
            if (icon.alt === icon.closest('button').textContent.trim()) icon.alt = '';
        });

        document.querySelectorAll('.table-wrap').forEach(el => {
            if (el.dataset.scrollInit) return;
            el.dataset.scrollInit = '1';
            const update = () => {
                const canRight = el.scrollWidth - el.scrollLeft - el.clientWidth > 1;
                const canLeft = el.scrollLeft > 1;
                el.classList.toggle('can-scroll-right', canRight);
                el.classList.toggle('can-scroll-left', canLeft);
            };
            el.addEventListener('scroll', update, {passive: true});
            new ResizeObserver(update).observe(el);
            update();
        });
    }
    new MutationObserver(syncControls).observe(
        document.body, {childList: true, subtree: true}
    );
    syncControls();
}
"""

# On a phone the result is below the fold. Skip the empty/ready states and
# leave the reader alone if they moved on to settings or another control.
_RESULT_JS = """\
const status = document.createElement("span");
status.setAttribute("role", "status");
status.className = "bibr-reader-status";
element.before(status);
watch("value", () => requestAnimationFrame(() => {
    status.textContent = element.querySelector(".bibr-ready")?.textContent || "";
    const card = element.querySelector(".bibr-card, .bibr-error");
    if (!card || !document.activeElement?.closest(".bibr-actions")) return;
    const bounds = card.getBoundingClientRect();
    if (bounds.top < 0 || bounds.bottom > window.innerHeight) {
        card.scrollIntoView({block: "start"});
    }
    const heading = card.querySelector("h2, h3");
    if (heading) {
        heading.tabIndex = -1;
        heading.focus({preventScroll: true});
    }
}));
"""

_HEADER_HTML = (
    '<h1><a href="https://bibr.org/" target="_blank" rel="noopener noreferrer">'
    '<span aria-hidden="true">🦫</span> bibr</a></h1>'
    "<p>Extract text, authors, references, tables and statistics from a research paper.</p>"
)

_READY_HTML = '<p class="bibr-ready">Ready. Click <strong>Extract</strong> to read this paper.</p>'


def _paper_actions(
    *, limit_mb: int, max_pages: int, public_notice: str | None
) -> tuple[gr.Button, gr.File, gr.Button]:
    """The no-upload sample and the separate upload action, in mobile reading order."""
    formats = f"{_FORMATS_TEXT}. Up to {limit_mb} MB"
    if max_pages:
        formats += f", PDFs up to {max_pages} pages"

    with gr.Column(min_width=0, elem_classes="bibr-actions"):
        with gr.Row(elem_classes="bibr-sample"):
            sample_btn = gr.Button("Try a sample paper")
            gr.Markdown("Two-page example. No upload needed.", scale=1, min_width=240)
        with gr.Column(min_width=0, elem_classes="bibr-upload"):
            gr.Markdown(f"## Upload a paper\n\n{formats}.")
            if public_notice:
                gr.Markdown(public_notice, elem_classes="bibr-public-notice")
            file_input = gr.File(
                label=f"Your paper. {formats}.",
                show_label=False,
                height=72,
                file_count="single",
                file_types=_ALLOWED_EXTENSIONS,
                elem_classes="bibr-drop",
            )
            run_btn = gr.Button("Extract", variant="primary", interactive=False)

    if public_notice:
        gr.Markdown(
            f"[Set up OCR for scans]({_DEMO_GUIDE_URL}#scanned-pdfs) "
            f"[Batch papers in Colab]({_COLAB_URL}) "
            "[Run locally](https://bibr.org/getting-started/install/)",
            elem_classes="bibr-links",
        )
    return sample_btn, file_input, run_btn


def _max_file_size_mb() -> int:
    """The upload limit in MB, from ``DEMO_MAX_FILE_SIZE_MB`` (default 10).

    Any value that is not a positive whole number raises ValueError: ``0`` or
    a negative limit would refuse every upload.
    """
    raw = os.environ.get("DEMO_MAX_FILE_SIZE_MB", str(_DEFAULT_MAX_FILE_SIZE_MB))
    try:
        limit = int(raw)
        if limit <= 0:
            raise ValueError
    except ValueError:
        raise ValueError(
            f"DEMO_MAX_FILE_SIZE_MB must be a positive whole number of MB; got {raw!r}"
        ) from None
    return limit


class _ShownError(Exception):
    """A failure the page explains: a title, then paragraphs of HTML (already escaped)."""

    def __init__(self, title: str, *paragraphs: str):
        super().__init__(title)
        self.heading = title
        self.paragraphs = paragraphs


def _max_pages() -> int:
    """Maximum PDF page count, from ``DEMO_MAX_PAGES`` (default 0 = no limit).

    ``0`` disables the cap. Any other value that is not a non-negative whole
    number raises ValueError so a typo cannot silently turn off the limit.
    """
    raw = os.environ.get("DEMO_MAX_PAGES", str(_DEFAULT_MAX_PAGES))
    try:
        limit = int(raw)
        if limit < 0:
            raise ValueError
    except ValueError:
        raise ValueError(
            f"DEMO_MAX_PAGES must be a whole number of pages, or 0 for no limit; got {raw!r}"
        ) from None
    return limit


def _queue_max_size() -> int | None:
    """Maximum Gradio queue length, from ``DEMO_QUEUE_MAX_SIZE`` (default 0 = Gradio default).

    ``0`` leaves Gradio's default queue settings untouched and returns ``None``.
    """
    raw = os.environ.get("DEMO_QUEUE_MAX_SIZE", str(_DEFAULT_QUEUE_MAX_SIZE))
    try:
        limit = int(raw)
        if limit < 0:
            raise ValueError
    except ValueError:
        raise ValueError(
            f"DEMO_QUEUE_MAX_SIZE must be a whole number, or 0 for Gradio's default; got {raw!r}"
        ) from None
    return limit or None


def _public_notice() -> str | None:
    """Confidentiality/public-demo notice from ``DEMO_PUBLIC_NOTICE``.

    ``true``/``1``/``yes``/``on``/``default`` shows the built-in public demo
    warning; unset/``false``/``0``/``no``/``off`` hides it; any other non-empty
    string is rendered as the notice text.
    """
    raw = os.environ.get("DEMO_PUBLIC_NOTICE")
    if raw is None:
        return None
    stripped = raw.strip()
    lowered = stripped.lower()
    if lowered in _PUBLIC_NOTICE_FALSE:
        return None
    if lowered in _PUBLIC_NOTICE_TRUE:
        return _DEFAULT_PUBLIC_NOTICE_MD
    return stripped


def _bool_setting(name: str) -> bool:
    """A ``DEMO_*`` switch: true/1/yes/on, or unset/false/0/no/off. Anything else is an error."""
    raw = os.environ.get(name)
    if raw is None:
        return False
    lowered = raw.strip().lower()
    if lowered in _BOOL_TRUE:
        return True
    if lowered in _BOOL_FALSE:
        return False
    raise ValueError(f"{name} must be a boolean (true/false/1/0); got {raw!r}")


def _zerogpu_enabled() -> bool:
    """Whether to run extraction inside Hugging Face ZeroGPU's ``@spaces.GPU`` (``DEMO_ZEROGPU``).

    Off unless ``DEMO_ZEROGPU`` is true, on ZeroGPU hardware too. ZeroGPU runs
    each request in a newly forked worker that loads every model again (about
    50 s for a one-page paper on the public Space) and reserves
    ``DEMO_ZEROGPU_DURATION`` of the visitor's daily GPU quota each time. The
    pipeline the demo keeps loaded on the CPU reads the same paper in seconds,
    so ZeroGPU is for long papers on a Space whose visitors sign in.
    """
    return _bool_setting("DEMO_ZEROGPU")


def _warmup_mode() -> str:
    """How to warm the Standard models (``DEMO_WARMUP``): ``"off"``, ``"sync"``, or ``"background"``.

    - Unset / ``false`` / ``0``: load lazily on the first paper (default).
    - ``true`` / ``1``: load directly onto the demo's pipeline before the page
      is served, so the first visitor waits no longer than the others.
    - ``background``: return immediately so the web server binds its port right
      away (fast cold wakes on Spaces), while warming the demo's pipeline in a
      background daemon thread.
    """
    raw = os.environ.get("DEMO_WARMUP")
    if raw is None:
        return "off"
    lowered = raw.strip().lower()
    if lowered in _BOOL_FALSE:
        return "off"
    if lowered in _BOOL_TRUE:
        return "sync"
    if lowered in _WARMUP_BACKGROUND:
        return "background"
    raise ValueError(f"DEMO_WARMUP must be a boolean (true/false/1/0) or 'background'; got {raw!r}")


def _warmup_enabled() -> bool:
    """Whether to warm the Standard models (``DEMO_WARMUP``, default off)."""
    return _warmup_mode() != "off"


def _zerogpu_duration() -> int:
    """Per-request ZeroGPU lease duration in seconds (``DEMO_ZEROGPU_DURATION``, default 60)."""
    raw = os.environ.get("DEMO_ZEROGPU_DURATION", str(_DEFAULT_ZEROGPU_DURATION))
    try:
        duration = int(raw)
        if duration <= 0:
            raise ValueError
    except ValueError:
        raise ValueError(
            f"DEMO_ZEROGPU_DURATION must be a positive whole number of seconds; got {raw!r}"
        ) from None
    return duration


def _resolve_zerogpu_decorator(*, enabled: bool, duration: int):
    """Return ``spaces.GPU(duration=duration)`` when ZeroGPU is enabled and available."""
    if not enabled:
        return None
    try:
        import spaces
    except ImportError:
        logger.warning(
            "DEMO_ZEROGPU is enabled, but the 'spaces' package is not installed; "
            "running without @spaces.GPU."
        )
        return None
    gpu_decorator = getattr(spaces, "GPU", None)
    if gpu_decorator is None:
        logger.warning("The installed 'spaces' package has no GPU decorator; running without it.")
        return None
    return gpu_decorator(duration=duration)


class _ZeroGPUConfig(TypedDict, total=False):
    mode: str
    ocr_backend: str | None
    llm_backend: str | None
    refs: RefParseStrategy | None
    memory_mode: MemoryMode
    redact: bool


async def _process_upload(
    pipeline: "LocalPipeline", file_path: str, *, redact: bool, progress=None
) -> dict:
    """Keep the original filename out of pipeline warnings on a public demo."""
    if not redact:
        return await pipeline.process_file(file_path, progress=progress)

    # Use the same in-memory input as the HTTP API. The parser needs the extension
    # but no stage (including a failing OCR stage) needs the user's filename.
    path = Path(file_path)
    suffix = file_extension_of(path)
    if suffix not in SUPPORTED_EXTENSIONS:
        raise _ShownError("Unsupported file", f"Choose a {_FORMATS_TEXT} file.")
    try:
        content = await asyncio.to_thread(path.read_bytes)
    except OSError:
        raise _ShownError("Cannot read the upload", "Choose the file again.") from None
    paper = await pipeline.process_file(f"upload{suffix}", content=content, progress=progress)
    # Restore the normal source and stem-based ID only in this user's export.
    paper["source"]["file_name"] = path.name
    paper["paper_id"] = file_stem_of(path)
    return paper


def _extract_paper_for_zerogpu(
    file_path: str | None,
    config: _ZeroGPUConfig,
) -> dict[str, Any]:
    """Module-level, picklable extraction step for Hugging Face ZeroGPU.

    ZeroGPU runs ``@spaces.GPU`` functions across a multiprocessing boundary,
    so the decorated callable must live at module scope and exchange only plain
    picklable values (no closures, Gradio components, or custom exceptions).
    """
    if file_path is None:
        return {"status": "empty"}
    try:
        _check_file_size(file_path)
        _check_page_count(file_path)
    except _ShownError as shown:
        return {
            "status": "shown_error",
            "heading": shown.heading,
            "paragraphs": list(shown.paragraphs),
            "file_path": str(file_path),
        }

    from bibr.exceptions import (
        BibrError,
        InputValidationError,
        ProcessingError,
        UpstreamServiceError,
    )
    from bibr.local.pipeline import LocalPipeline

    async def _run() -> dict[str, Any]:
        pipeline = LocalPipeline(
            memory_mode=config.get("memory_mode") or "balanced",
            ocr_backend=config.get("ocr_backend"),
            llm_backend=config.get("llm_backend"),
            ref_parse_strategy=config.get("refs"),
            mode=config.get("mode") or "standard",
        )
        try:
            return await _process_upload(pipeline, file_path, redact=config.get("redact", False))
        finally:
            await pipeline.aclose()

    coro = _run()
    try:
        paper_json = asyncio.run(coro)
    except Exception as exc:  # noqa: BLE001 — serialized safely back to the UI process
        coro.close()
        return {
            "status": "error",
            "is_bibr_error": isinstance(exc, BibrError),
            "is_processing": isinstance(exc, ProcessingError),
            "is_validation": isinstance(exc, InputValidationError),
            "is_upstream": isinstance(exc, UpstreamServiceError),
            "error_code": getattr(exc, "error_code", None),
            "outage": bool(getattr(exc, "outage", False)),
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "file_path": str(file_path),
        }
    return {"status": "ok", "paper_json": paper_json, "file_path": str(file_path)}


def _warm_up_pipeline(
    pipeline: Any, *, text_layer_route: bool, max_workers: int | None = None
) -> float:
    """Load the Standard models directly onto *pipeline* and return the seconds it took.

    Warms *pipeline*'s own ``ResourceManager`` in place (layout, sentence
    segmenter, front-role classifier, paper/section classifiers, front-matter
    tagger, statement tagger, NER parser, reference segmenters, and on the
    text-layer route the table/formula specialists) rather than creating and
    closing a throwaway pipeline that would unload its owned models.

    Safe to call from a thread with no event loop or when the caller already
    has a running event loop: ``ClassifierResources.start()`` binds no loop
    resources until the first ``submit()`` call.
    """
    rm = getattr(pipeline, "_resources", None)
    if rm is None:
        # Lightweight test/mock pipeline without a ResourceManager: fall back
        # to running the bundled sample paper in a dedicated thread.
        failure: list[BaseException] = []

        def _run_fake(path: str) -> None:
            try:
                asyncio.run(pipeline.process_file(path))
            except BaseException as exc:  # noqa: BLE001 — re-raised in caller
                failure.append(exc)

        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="bibr_warmup_") as folder:
            path = os.path.join(folder, "sample_paper.pdf")
            with open(path, "wb") as fh:
                fh.write(_sample_paper_bytes())
            thread = threading.Thread(target=_run_fake, args=(path,), name="bibr-demo-warmup-fake")
            thread.start()
            thread.join()
        if failure:
            raise failure[0]
        return time.perf_counter() - started

    from concurrent.futures import ThreadPoolExecutor

    from bibr.utils.onnx_providers import available_cpu_count

    config = pipeline._config

    def _start_classifiers() -> None:
        asyncio.run(rm.start_classifiers())

    def _preload_ref_models() -> None:
        if config.memory_mode == "aggressive":
            return
        effective_settings = config.effective_settings(pipeline.settings)
        _, parser = config.reference_strategies(effective_settings)
        if parser == "off":
            return
        try:
            from bibr.extract.ref_extractor import (
                _get_geom_segmenter,
                _get_geom_tagger,
                _get_text_segmenter,
            )

            for fn in (_get_geom_segmenter, _get_geom_tagger, _get_text_segmenter):
                try:
                    fn(effective_settings)
                except Exception:  # noqa: BLE001 — best-effort warmup
                    logger.debug("Demo warmup skipped %s", fn.__name__, exc_info=True)
        except Exception:  # noqa: BLE001 — best-effort warmup
            logger.debug("Demo warmup skipped ref segmenters", exc_info=True)

    started = time.perf_counter()
    # Load layout + segmenter + classifiers first (largest models); on 2+ CPUs,
    # load independent ONNX sessions two at a time to speed up cold container boots.
    primary_tasks = [
        rm.ensure_layout,
        rm.ensure_segmenter,
        _start_classifiers,
        rm.ensure_front_role,
        lambda: rm.preload_standard_models(config=config, text_layer_route=text_layer_route),
        _preload_ref_models,
    ]
    workers = (
        max(1, int(max_workers))
        if max_workers is not None
        else (2 if available_cpu_count() >= 2 else 1)
    )
    if workers == 1:
        for task in primary_tasks:
            task()
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bibr-warmup") as pool:
            futures = [pool.submit(task) for task in primary_tasks]
            for fut in futures:
                fut.result()
    return time.perf_counter() - started


class _ZeroGPURuntimeError(RuntimeError):
    """Preserve worker error metadata without importing the remote exception type."""

    error_code: str | None
    outage: bool


def _reconstruct_zerogpu_error(payload: dict[str, Any]) -> Exception:
    """Rebuild a lightweight exception matching *payload* for :func:`_explain_failure`."""
    from bibr.exceptions import InputValidationError, ProcessingError, UpstreamServiceError

    message = str(payload.get("message") or "Extraction failed")
    code = payload.get("error_code")
    outage = bool(payload.get("outage"))
    if payload.get("is_processing"):
        return ProcessingError(message, error_code=code, outage=outage)
    if payload.get("is_upstream"):
        return UpstreamServiceError("demo", message)
    # An explicit outage takes precedence over a generic validation failure.
    if payload.get("is_validation") and not outage:
        validation = InputValidationError(message)
        if code is not None:
            validation.error_code = code
        return validation
    exc = _ZeroGPURuntimeError(message)
    exc.error_code = code
    exc.outage = outage
    return exc


def _log_file_label(file_name: str, *, redact: bool) -> str:
    """Label an uploaded file in server logs without leaking names on public demos."""
    if not redact:
        return file_name
    ext = os.path.splitext(file_name)[1].lower()
    return f"uploaded {ext} file" if ext in SUPPORTED_EXTENSIONS else "uploaded file"


def _check_file_size(file_path: str) -> None:
    """Raise :class:`_ShownError` if the file exceeds the size limit."""
    limit_mb = _max_file_size_mb()
    try:
        size = os.path.getsize(file_path)
    except OSError:
        raise _ShownError("Cannot read the upload", "Choose the file again.") from None
    if size > limit_mb * 1024 * 1024:
        size_mb = size / (1024 * 1024)
        raise _ShownError(
            "This file is too large for the demo",
            f"It is {size_mb:.1f} MB, and this demo takes files up to {limit_mb} MB.",
            "Try a smaller version of the paper (without supplements, for example), or "
            "install bibr and run <code>bibr chew</code> on it on your own computer.",
        )


def _check_page_count(file_path: str) -> None:
    """Raise :class:`_ShownError` if a PDF exceeds ``DEMO_MAX_PAGES``."""
    limit = _max_pages()
    if limit <= 0 or os.path.splitext(file_path)[1].lower() != ".pdf":
        return
    from bibr.ocr.utils import get_pdf_page_count

    try:
        with open(file_path, "rb") as fh:
            page_count = get_pdf_page_count(fh.read())
    except Exception:  # noqa: BLE001 — encrypted/corrupted PDFs fail through the normal explainer
        return
    if page_count > limit:
        raise _ShownError(
            "This PDF has too many pages for the demo",
            f"It has {page_count} pages, and this demo takes PDFs up to {limit} pages.",
            "Try a shorter paper, or install bibr and run <code>bibr chew</code> on it "
            "on your own computer.",
        )


def _slug(paper_json: dict) -> str:
    """A file name stem for the downloads: the DOI, else the title, cut at a word."""
    metadata = paper_json.get("metadata", {}) or {}
    raw = metadata.get("doi") or metadata.get("title") or ""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw)).strip("_.")
    if len(slug) > 60:
        cut = slug[:61]
        # Cut at the last word boundary that keeps a useful stem.
        boundary = max(cut.rfind("_"), cut.rfind("-"))
        slug = cut[:boundary] if boundary >= 20 else slug[:60]
        slug = slug.rstrip("_.-")
    return slug or "bibr"


def _export_folder() -> str:
    """A new folder inside Gradio's temp folder for one paper's downloads.

    Inside it, Gradio serves the files in place and deletes them with the
    uploads (``DEMO_CACHE_TTL_SECONDS``). A file outside it would be copied in,
    and the original never deleted. Gradio removes only the files, not their
    empty folder; the web demo guide describes a sweep for a hosted demo.
    """
    from gradio.utils import get_upload_folder

    upload_folder = get_upload_folder()
    os.makedirs(upload_folder, exist_ok=True)
    return tempfile.mkdtemp(prefix="bibr_json_", dir=upload_folder)


def _write_json_file(paper_json: dict, suffix: str = "", folder: str | None = None) -> str:
    """Serialize the full bibr JSON to a file named after the DOI or title.

    Returns the path so a DownloadButton can serve it; the basename becomes the
    downloaded filename. ``suffix`` disambiguates variants (e.g. no-images).
    """
    folder = folder or _export_folder()
    path = os.path.join(folder, f"{_slug(paper_json)}{suffix}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(paper_json, fh, indent=2, ensure_ascii=False)
    return path


def _write_references_file(paper_json: dict, fmt: str, folder: str) -> str | None:
    """The paper's references as BibTeX (``bibtex``) or RIS (``ris``); None when it has none."""
    from bibr.export.citations import render_references

    text, count = render_references([paper_json], fmt)
    if not count:
        return None
    path = os.path.join(folder, f"{_slug(paper_json)}.{'bib' if fmt == 'bibtex' else 'ris'}")
    # newline="" keeps RIS's CRLF line endings as they are on every platform.
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    return path


def _write_data_tables_zip(paper_json: dict, folder: str) -> str:
    """The paper as bibr's data tables (one Parquet file per table), zipped."""
    from bibr.export.tables import write_tables

    tables_dir = tempfile.mkdtemp(prefix="tables_", dir=folder)
    report = write_tables([paper_json], tables_dir)
    path = os.path.join(folder, f"{_slug(paper_json)}-data-tables.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for table_path in report.files.values():
            zf.write(table_path, arcname=os.path.basename(table_path))
    for table_path in report.files.values():
        os.remove(table_path)
    os.rmdir(tables_dir)
    return path


def _write_statistics_file(paper_json: dict, folder: str) -> str | None:
    """The paper's statistics with their sentences as a CSV file; None when it has none."""
    from bibr.export.spreadsheet import write_statistics

    if not paper_json.get("stat"):
        return None
    path = os.path.join(folder, f"{_slug(paper_json)}-statistics.csv")
    write_statistics([paper_json], path)
    return path


def _write_tables_csv_zip(paper_json: dict, folder: str) -> str | None:
    """Each table printed in the paper as a CSV file, zipped; None when it has none."""
    from bibr.export.spreadsheet import UTF8_MARK, write_csv

    files: list[tuple[str, str]] = []
    for position, table in enumerate(paper_json.get("table") or [], start=1):
        contents = table.get("contents")
        if not contents or not isinstance(contents, list):
            continue
        buffer = io.StringIO(UTF8_MARK, newline="")
        buffer.seek(0, io.SEEK_END)
        write_csv(buffer, contents)
        label = re.sub(r"[^A-Za-z0-9._-]+", "_", str(table.get("label") or position))
        files.append((f"table_{label}.csv", buffer.getvalue()))
    if not files:
        return None
    path = os.path.join(folder, f"{_slug(paper_json)}-tables-csv.zip")
    seen: set[str] = set()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for position, (name, text) in enumerate(files, start=1):
            if name in seen:
                name = f"{name[:-4]}_{position}.csv"
            seen.add(name)
            zf.writestr(name, text)
    return path


def _write_downloads(paper_json: dict, stripped_json: dict, with_no_images: bool) -> dict:
    """Write every download for one paper into one folder; a path, or None, per kind.

    A download that fails is left out (and logged) rather than failing the run.
    """
    folder = _export_folder()
    paths: dict[str, str | None] = {"json": _write_json_file(paper_json, folder=folder)}
    if with_no_images:
        paths["json_no_images"] = _write_json_file(
            stripped_json, suffix=".no-images", folder=folder
        )
    writers = {
        "bibtex": lambda: _write_references_file(paper_json, "bibtex", folder),
        "ris": lambda: _write_references_file(paper_json, "ris", folder),
        "data_tables": lambda: _write_data_tables_zip(paper_json, folder),
        "tables_csv": lambda: _write_tables_csv_zip(paper_json, folder),
        "statistics_csv": lambda: _write_statistics_file(paper_json, folder),
    }
    for kind, write in writers.items():
        try:
            paths[kind] = write()
        except Exception:  # noqa: BLE001 — one missing download must not hide the results
            logger.warning("Could not write the %s download", kind, exc_info=True)
            paths[kind] = None
    return paths


def _strip_figure_images(paper_json: dict) -> dict:
    """Return a shallow copy of the bibr JSON with base64 figure images dropped.

    Keeps the JSON tree viewer readable and backs the "no images" download.
    """
    figures = paper_json.get("figure")
    if not figures:
        return paper_json
    stripped = dict(paper_json)
    stripped["figure"] = [
        {**f, "image": None} if isinstance(f, dict) and f.get("image") else f for f in figures
    ]
    return stripped


def _sample_paper_bytes() -> bytes:
    """The synthetic sample paper that ships with bibr (``bibr/data/sample_paper.pdf``)."""
    return resources.files("bibr").joinpath("data", "sample_paper.pdf").read_bytes()


def _copy_sample_paper() -> str:
    """Copy the sample paper into Gradio's temp folder, which Gradio may serve from."""
    from gradio.utils import get_upload_folder

    upload_folder = get_upload_folder()
    os.makedirs(upload_folder, exist_ok=True)
    folder = tempfile.mkdtemp(prefix="bibr_sample_", dir=upload_folder)
    path = os.path.join(folder, "sample_paper.pdf")
    with open(path, "wb") as fh:
        fh.write(_sample_paper_bytes())
    return path


# ``:`` and ``@`` stop GFM autolinks (bare URLs and email addresses), ``$``
# stops gr.Markdown's ``$$`` LaTeX delimiter.
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~:@$])")


def _md_text(value: object) -> str:
    """Show extracted text literally in Markdown: no HTML, links, images or emphasis.

    Titles and keywords come from the uploaded document, so a crafted PDF could
    otherwise make the viewer's browser load an outside image or follow a link.
    Quotes are left as they are: the ``#`` of an entity such as ``&#x27;``
    would be escaped, and the entity shown literally.
    """
    flat = " ".join(str(value).split())
    return _MD_SPECIAL.sub(r"\\\1", _esc(flat, quote=False))


def _flat(value: object) -> str:
    """Text from the document on one line, HTML-escaped."""
    return _esc(" ".join(str(value).split()))


def _inline_html(formatted: object, plain: object, *, flatten: bool = False) -> str:
    """Render schema 12.6 inline markup safely, falling back to escaped plain text.

    Re-parses and re-renders through ``bibr.utils.inline_markup`` so only the
    four whitelisted inline tags (``<b>``, ``<i>``, ``<sub>``, ``<sup>``) can
    ever appear as HTML; all other markup is escaped and tags are guaranteed
    properly nested.
    """
    if isinstance(formatted, str) and formatted:
        from bibr.utils.inline_markup import parse as parse_inline
        from bibr.utils.inline_markup import render as render_inline

        text, styles = parse_inline(formatted)
        if flatten:
            # Collapse whitespace runs while preserving per-character styles.
            collapsed_chars: list[str] = []
            collapsed_styles: list[int] = []
            in_ws = False
            for ch, st in zip(text, styles, strict=True):
                if ch.isspace():
                    if collapsed_chars and not in_ws:
                        collapsed_chars.append(" ")
                        collapsed_styles.append(st)
                    in_ws = True
                else:
                    collapsed_chars.append(ch)
                    collapsed_styles.append(st)
                    in_ws = False
            if collapsed_chars and collapsed_chars[-1] == " ":
                collapsed_chars.pop()
                collapsed_styles.pop()
            text = "".join(collapsed_chars)
            styles = collapsed_styles
        return render_inline(text, styles)
    return _flat(plain) if flatten else _esc(str(plain))


def _doi_url(doi: str) -> str:
    """The doi.org link for a DOI; every character that could leave the path is encoded."""
    return "https://doi.org/" + quote(doi.strip(), safe="/")


def _doi_link_html(doi: str) -> str:
    return (
        f'<a href="{_esc(_doi_url(doi))}" target="_blank" rel="noopener noreferrer">'
        f"{_flat(doi)}</a>"
    )


def _doi_link_md(doi: object) -> str:
    """A DOI as a Markdown link for a table cell; empty when there is none."""
    if not doi:
        return ""
    return f"[{_md_text(doi)}]({_doi_url(str(doi))})"


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _author_name(author: dict) -> str:
    # A group author's whole name is ``literal``.
    return " ".join(filter(None, [author.get("given"), author.get("family")])) or (
        author.get("literal") or ""
    )


def _year_of(metadata: dict) -> str:
    """The publication year from ``published_date`` (ISO), else from the printed date."""
    for value in (metadata.get("published_date"), metadata.get("published")):
        match = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", str(value or ""))
        if match:
            return match.group(1)
    return ""


def _venue_parts(metadata: dict) -> list[str]:
    """Journal, year, volume(issue) and pages, as escaped HTML parts."""
    parts = []
    if metadata.get("journal"):
        parts.append(f"<em>{_flat(metadata['journal'])}</em>")
    year = _year_of(metadata)
    if year:
        parts.append(year)
    volume, issue = metadata.get("volume"), metadata.get("issue")
    if volume:
        parts.append(f"vol. {_flat(volume)}" + (f" ({_flat(issue)})" if issue else ""))
    elif issue:
        parts.append(f"issue {_flat(issue)}")
    first, last = metadata.get("first_page"), metadata.get("last_page")
    if first and last and first != last:
        parts.append(f"pp. {_flat(first)}–{_flat(last)}")
    elif first:
        parts.append(f"p. {_flat(first)}")
    return parts


def _build_paper_card_html(result: dict) -> str:
    """The result header: what a reader looks for first, then small counts.

    Every value from the document is escaped (``_esc``); the DOI link is built
    from an encoded DOI, so it can only point at doi.org.
    """
    meta = result.get("metadata", {}) or {}
    parts = ['<div class="bibr-card">']
    parts.append(
        f"<h2>{_inline_html(meta.get('title_formatted'), meta.get('title') or '(No title found)', flatten=True)}</h2>"
    )

    authors = result.get("authors", []) or []
    names = []
    for author in authors:
        name = _author_name(author)
        if not name:
            continue
        mark = "<sup>*</sup>" if author.get("corresponding") else ""
        names.append(f"{_flat(name)}{mark}")
    if names:
        note = ""
        if any(a.get("corresponding") for a in authors):
            note = ' <span class="bibr-small">(* corresponding author)</span>'
        parts.append(f'<p class="bibr-authors">{", ".join(names)}{note}</p>')

    venue = _venue_parts(meta)
    if meta.get("doi"):
        venue.append(f"DOI {_doi_link_html(str(meta['doi']))}")
    if venue:
        parts.append(f'<p class="bibr-meta">{" · ".join(venue)}</p>')

    if meta.get("keywords"):
        keywords = "; ".join(_flat(k) for k in meta["keywords"])
        parts.append(f'<p class="bibr-small"><strong>Keywords:</strong> {keywords}</p>')

    abstract = meta.get("abstract")
    if abstract:
        text = _inline_html(meta.get("abstract_formatted"), abstract, flatten=True)
        if len(abstract) > 900:
            # A checkbox and a label open the rest without any script.
            parts.append(
                '<div class="bibr-abstract"><input type="checkbox" class="bibr-more" '
                'id="bibr-abstract-more">'
                f'<p class="bibr-clamp"><strong>Abstract.</strong> {text}</p>'
                '<label class="bibr-more-label" for="bibr-abstract-more">'
                '<span class="bibr-show">Show the whole abstract</span>'
                '<span class="bibr-hide">Show less</span></label></div>'
            )
        else:
            parts.append(
                f'<div class="bibr-abstract"><p><strong>Abstract.</strong> {text}</p></div>'
            )

    classification = []
    if meta.get("paper_type"):
        classification.append(f"Paper type: {_flat(meta['paper_type'])}")
    if meta.get("oecd_l1"):
        field = _flat(meta["oecd_l1"])
        if meta.get("oecd_l2"):
            field += f" › {_flat(meta['oecd_l2'])}"
        classification.append(f"Field: {field}")
    if classification:
        parts.append(f'<p class="bibr-small">{" · ".join(classification)}</p>')

    counts = [
        (len(authors), "author"),
        (len(result.get("bib", []) or []), "reference"),
        (
            len([s for s in result.get("sections", []) or [] if s.get("level", 0) > 0]),
            "section",
        ),
        (len(result.get("table", []) or []), "table"),
        (len(result.get("figure", []) or []), "figure"),
        (len(result.get("eq", []) or []), "statistic"),
        (
            sum(x.get("xref_type") == "bib" for x in result.get("xrefs") or []),
            "in-text citation",
        ),
        (len(result.get("urls", []) or []), "link"),
    ]
    summary = " · ".join(_plural(n, word) for n, word in counts if n)
    if summary:
        parts.append(f'<p class="bibr-counts">{summary}</p>')
    parts.append("</div>")
    return "\n".join(parts)


def _error_html(error: _ShownError) -> str:
    paragraphs = "".join(f"<p>{p}</p>" for p in error.paragraphs)
    return f'<div class="bibr-error" role="alert"><h3>{_esc(error.heading)}</h3>{paragraphs}</div>'


def _compute_section_levels(sections: list[dict]) -> None:
    """Compute level field for sections from parent_section_id tree (in-place)."""
    by_id = {s["section_id"]: s for s in sections}
    for s in sections:
        level = 1
        current = s
        seen = {s["section_id"]}
        while current.get("parent_section_id") and current["parent_section_id"] in by_id:
            pid = current["parent_section_id"]
            if pid in seen:
                break  # guard against cycles
            seen.add(pid)
            level += 1
            current = by_id[pid]
        s["level"] = level


def _parse_json_response(paper_json: dict) -> dict:
    """Normalize a JSON API response into the dict structure the builder functions expect."""
    metadata = paper_json.get("metadata", {})
    authors = paper_json.get("author", [])
    text = paper_json.get("text", [])
    sections = paper_json.get("section", [])
    urls = paper_json.get("url", [])
    bib = paper_json.get("bib", [])
    xrefs = paper_json.get("xref", [])
    figs = paper_json.get("figure", [])
    tbls = paper_json.get("table", [])
    footnotes = paper_json.get("footnote", [])
    equations = paper_json.get("stat") if "stat" in paper_json else paper_json.get("eq", [])

    # v12 keeps processing facts under ``extraction.diagnostics`` and the
    # affiliations in their own table; fold them back into the display rows.
    diagnostics = (paper_json.get("extraction") or {}).get("diagnostics") or {}
    metadata = {**metadata, **(diagnostics.get("paper_classification") or {})}
    scores = {
        row.get("section_id"): row.get("score")
        for row in diagnostics.get("section_classification") or []
    }
    if scores:
        sections = [
            {**s, "classification_score": scores.get(s.get("section_id"))} for s in sections
        ]
    affiliations = paper_json.get("affiliation") or []
    if affiliations:
        authors = [
            {
                **a,
                "affiliation": "; ".join(
                    row.get("text") or ""
                    for row in affiliations
                    if a.get("author_id") in (row.get("author_ids") or [])
                ),
            }
            for a in authors
        ]

    # Compute section levels from parent_section_id tree
    if sections:
        _compute_section_levels(sections)

    # bib_match is a top-level array in v10+; fall back to nested bib.match for v9 compat
    bib_matches = paper_json.get("bib_match", [])
    if not bib_matches:
        for b in bib:
            match = b.get("match", {}) or {}
            for source_name, m in match.items():
                if m is not None:
                    bib_matches.append({"bib_id": b["bib_id"], "service": source_name, **m})

    return {
        "metadata": metadata,
        "authors": authors,
        "text": text,
        "sections": sections,
        "bib": bib,
        "bib_matches": bib_matches,
        "xrefs": xrefs,
        "urls": urls,
        "table": tbls,
        "eq": equations,
        "figure": figs,
        "footnote": footnotes,
    }


def _cache_lifetime() -> tuple[int, int] | None:
    """Gradio ``delete_cache`` (frequency, age) from ``DEMO_CACHE_TTL_SECONDS``.

    Files are deleted once they are ``ttl`` seconds old, checked every
    ``_CACHE_SWEEP_SECONDS`` (or every ``ttl`` when shorter). ``0`` keeps them
    and returns None. Any other value that is not a positive whole number of
    seconds raises ValueError, so a typo cannot silently keep every file.
    """
    raw = os.environ.get("DEMO_CACHE_TTL_SECONDS", str(_DEFAULT_CACHE_TTL_SECONDS))
    try:
        ttl = int(raw)
        if ttl < 0:
            raise ValueError
    except ValueError:
        raise ValueError(
            "DEMO_CACHE_TTL_SECONDS must be a whole number of seconds, "
            f"or 0 to keep uploads and downloads; got {raw!r}"
        ) from None
    if ttl == 0:
        return None
    return (min(ttl, _CACHE_SWEEP_SECONDS), ttl)


def _explain_failure(exc: BaseException, *, file_name: str, text_layer_only: bool) -> _ShownError:
    """What a failed run says in the browser: what happened, then what to do next.

    Written for someone at a browser, who may not have started the demo: a
    command-line option is offered only as what to restart the demo with.
    bibr's own message, which can name paths and command-line flags, stays in
    the demo's log.
    """
    from bibr.exceptions import InputValidationError, ProcessingError, UpstreamServiceError

    name = f"<strong>{_flat(file_name)}</strong>"
    code = getattr(exc, "error_code", None)
    if isinstance(exc, ProcessingError) and code == "scan_needs_ocr":
        how = (
            "This demo reads the text layer only, without OCR (optical character "
            "recognition, which reads text from an image of a page)."
            if text_layer_only
            else "The OCR this demo uses did not read it."
        )
        return _ShownError(
            "This PDF is a scan, so the demo can't read it",
            f"{name} has no usable text layer: its pages are pictures of text. {how}",
            "Try a copy of the paper from the publisher's site, which usually has a text "
            "layer. If you started this demo yourself, restart it with an OCR backend, for "
            "example <code>bibr demo --ocr anthropic</code> (a cloud model that needs an "
            "Anthropic API key; the page images leave the machine the demo runs on). "
            f'<a href="{_DEMO_GUIDE_URL}#scanned-pdfs" target="_blank" '
            'rel="noopener noreferrer">See all OCR options</a> or '
            f'<a href="{_COLAB_URL}" target="_blank" rel="noopener noreferrer">'
            "choose OCR in Google Colab</a> for non-confidential papers.",
        )
    if code == "corrupted_file":
        return _ShownError(
            "bibr couldn't open this file",
            f"{name} looks damaged, or it is not really the kind of file its name says "
            "(for example, another file renamed to .pdf).",
            "Check that it opens on your computer, then download it again or try another "
            f"copy. The demo reads {_FORMATS_TEXT} files.",
        )
    if code == "encrypted_file":
        return _ShownError(
            "This file is password-protected",
            f"bibr can't read {name} because it is encrypted.",
            "Save a copy without the password (most PDF readers can), then upload that.",
        )
    if code == "unsupported_format":
        return _ShownError(
            "bibr can't read this kind of file",
            f"{name} is not a kind of file bibr reads, or its content is not what its name "
            "says (a .pdf that is not a PDF, for example).",
            f"Upload a {_FORMATS_TEXT} file.",
        )
    if getattr(exc, "outage", False) or isinstance(exc, UpstreamServiceError):
        return _ShownError(
            "A service the demo needs didn't respond",
            f"Reading {name} stopped because a model or service the demo uses was "
            "unavailable. This is not a problem with your paper.",
            "Try again in a minute. If it keeps happening, the details are in the demo's log.",
        )
    if code in ("ocr_failed", "ocr_mostly_failed"):
        return _ShownError(
            "Reading the text with OCR failed",
            f"The OCR backend returned too little text for {name}.",
            "Try again. If it keeps failing, whoever runs the demo can check the OCR "
            "backend with <code>bibr doctor</code>.",
        )
    if isinstance(exc, (ProcessingError, InputValidationError)):
        return _ShownError(
            "bibr couldn't finish reading this paper",
            f"Something in {name} stopped the extraction.",
            "Try another copy or another paper. The details are in the demo's log; if "
            "the same file keeps failing, please "
            f'<a href="{_ISSUES_URL}" target="_blank" rel="noopener noreferrer">report it</a>.',
        )
    return _ShownError(
        "Something went wrong",
        f"The demo hit an unexpected error while reading {name}. This is most likely a "
        "bug in bibr, not a problem with your file.",
        "Try again, or try another paper. The details are in the demo's log; please "
        f'<a href="{_ISSUES_URL}" target="_blank" rel="noopener noreferrer">report it</a> '
        "if it keeps happening.",
    )


# Plain-language notes for the warnings a reader can act on. Others stay in the
# JSON (extraction.warnings); the notes say how many.
_WARNING_NOTES: dict[str, str] = {
    "TEXT_LAYER_TABLE_REBUILT": "Tables were rebuilt from the positions of the words in the "
    "PDF, not read by an OCR model, so merged or multi-line cells may be split.",
    "TEXT_LAYER_REGION_UNREAD": "Some parts of the pages (often text inside figures) are "
    "drawn as images, so they are empty here. OCR can read them.",
    "TEXT_LAYER_PAGE_UNUSABLE": "Some pages have no usable text layer (they may be "
    "scanned), so their text is missing. OCR can read them.",
    "TEXT_LAYER_GLYPHS_UNMAPPED": "Some characters in the PDF have no text equivalent and "
    "show as �; a letter or symbol may be missing there.",
    "TEXT_LAYER_PRIVATE_USE_DROPPED": "Some symbols in the PDF are not standard characters "
    "and were left out.",
    "TEXT_LAYER_FORMULA_TEXT": "Formulas were read as plain text, so sub- and superscripts "
    "may be lost.",
    "TEXT_LAYER_OCR_LAYER_READ": "Scanned pages were read from the text the PDF already "
    "carries, which is often less accurate than OCR.",
    "TEXT_LAYER_READ_ERROR": "bibr failed to read some of the PDF text, so it is missing. "
    "This is a bug in bibr; please report it.",
    "OCR_BACKEND_UNAVAILABLE": "No OCR could run, so the PDF was read from its text layer "
    "only and any scanned pages are missing.",
    "OCR_PAGE_FAILED": "OCR failed on part of the paper, so some text is missing.",
    "OCR_REGION_FAILED": "OCR failed on part of the paper, so some text is missing.",
    "OCR_SPECIALIST_FAILED": "Some formulas or tables could only be read from the PDF text. "
    "Check their formatting and contents against the paper.",
    "LOW_TEXT_QUALITY": "The text looks garbled in places; check the results against the paper.",
    "AUTHORS_EMPTY": "No authors were found.",
    "REF_SECTION_NOT_FOUND": "No reference list was found.",
    "REF_UNDER_EXTRACTION_SUSPECTED": "Some references may be missing from the list.",
    "PAPER_CLASSIFICATION_FAILED": "The paper type and field could not be worked out.",
    "CROSSREF_ENRICHMENT_TIMEOUT": "The Crossref lookup did not finish, so some references "
    "have no Crossref match.",
    "CROSSREF_ENRICHMENT_FAILED": "The Crossref lookup failed, so references have no "
    "Crossref match.",
    "DOCX_TABLE_DROPPED": "Some tables in the Word file could not be read and were left out.",
}

# Validation issues that mean "check this field against the paper".
_CHECK_FIELDS: dict[str, str] = {
    "VAL_TITLE_UNGROUNDED": "the title",
    "VAL_TITLE_GENERIC": "the title",
    "VAL_AUTHOR_MISSING": "the authors",
    "VAL_AUTHOR_UNGROUNDED": "the authors",
    "VAL_AUTHOR_OUTLIER": "the authors",
    "VAL_AUTHOR_FABRICATED": "the authors",
    "VAL_AUTHOR_UNCHECKED": "the authors",
    "VAL_AUTHOR_BLANK": "the authors",
    "VAL_AFFILIATION_UNGROUNDED": "the affiliations",
    "VAL_ABSTRACT_SUSPECT": "the abstract",
    "VAL_DOI_AMBIGUOUS": "the DOI",
    "VAL_REFERENCES_INCOMPLETE": "the references",
    "VAL_REF_LOW_YIELD": "the references",
    "VAL_REF_COUNT_MISMATCH": "the references",
}


def _standard_mode_note(message: str) -> str:
    """Format a legacy ``LLM_SKIPPED`` note, keeping the list of what was left undone."""
    match = re.search(r"Not produced:\s*(.+?)\.?\s*$", message or "")
    if match:
        left = match.group(1)
        # bibr's wording for two of the items, in a reader's words.
        left = re.sub(
            r"(\d+) ambiguous (citations?) left unlinked",
            r"links for \1 ambiguous in-text \2",
            left,
        )
        left = re.sub(
            r"statistics in (\d+) (sentences?) left to the regex pass",
            r"a closer check of the statistics in \1 \2",
            left,
        )
        return (
            f"This run used standard mode for metadata, so these were left out: {_md_text(left)}."
        )
    return (
        "This run used standard mode for metadata, so some "
        "details a language model adds are missing."
    )


def _fields_the_tagger_doubts(message: str) -> list[str]:
    """The fields the reasons name: "low_confidence_title", "affiliation_mark_unresolved"."""
    is_byline = "author" in message or "byline" in message
    fields = {
        "the title": "title" in message,
        "the authors": is_byline,
        "the affiliations": is_byline or "affiliation" in message,
        "the abstract": "abstract" in message,
    }
    return [field for field, is_named in fields.items() if is_named]


def _build_notes_md(paper_json: dict) -> str:
    """Plain-language notes on one run: what it did not do, and what to double-check."""
    extraction = paper_json.get("extraction") or {}
    notes: list[str] = []
    seen: set[str] = set()
    fields: list[str] = []
    other = 0
    for warning in extraction.get("warnings") or []:
        code = (warning or {}).get("code") or ""
        if code in seen:
            continue
        if code == "LLM_SKIPPED":
            notes.append(_standard_mode_note(warning.get("message") or ""))
        elif code == "FRONT_TAGGER_FLAGGED":
            # The title page was hard to read: said once, with the fields below.
            fields.extend(_fields_the_tagger_doubts(warning.get("message") or ""))
        elif code in _WARNING_NOTES:
            notes.append(_WARNING_NOTES[code])
        else:
            other += 1
            continue
        seen.add(code)
    for issue in (extraction.get("validation") or {}).get("issues") or []:
        code = (issue or {}).get("code") or ""
        field = _CHECK_FIELDS.get(code)
        if field and field not in fields:
            fields.append(field)
        elif code == "VAL_TABLE_SUSPECT":  # its message names the tables and their pages
            message = str(issue.get("message") or "")
            notes.append(f"{message[:1].upper()}{message[1:]}.")
    if fields:
        listed = ", ".join(fields[:-1]) + (" and " if len(fields) > 1 else "") + fields[-1]
        notes.append(f"bibr is less sure of {listed}; check them against the paper.")
    lines = [f"- {note}" for note in notes]
    if other:
        lines.append(
            f"- {_plural(other, 'more technical note')} "
            f"{'is' if other == 1 else 'are'} in the JSON download "
            "(`extraction.warnings`)."
        )
    return "\n".join(lines)


def _build_authors_data(result: dict) -> list[list]:
    """Authors table rows: name, affiliation, ORCID, email, corresponding."""
    return [
        [
            _author_name(a),
            a.get("affiliation") or "",
            a.get("orcid") or "",
            a.get("email") or "",
            "Yes" if a.get("corresponding") else "",
        ]
        for a in result.get("authors", [])
    ]


def _build_sections_data(result: dict) -> list[list]:
    """Sections table rows: heading, level, and the kind of section it was read as."""
    return [
        [
            s.get("header") or "",
            s.get("level", 0),
            "" if s.get("section_type") in (None, "", "unknown") else s["section_type"],
        ]
        for s in result.get("sections", [])
        if s.get("level", 0) > 0  # skip root
    ]


def _build_references_data(result: dict) -> list[list]:
    """References table rows: #, title, authors, year, venue, DOI (a doi.org link)."""
    return [
        [
            r.get("bib_id", ""),
            r.get("title") or "",
            r.get("authors") or "",
            str(r.get("year") or "") + (r.get("year_suffix") or ""),
            r.get("container") or r.get("publisher") or "",
            _doi_link_md(r.get("doi")),
        ]
        for r in result.get("bib", [])
    ]


def _format_bib_authors(authors) -> str:
    """Format bib_match authors (list of {given, family} dicts) into a readable string."""
    if not authors:
        return ""
    if isinstance(authors, str):
        return authors
    parts = []
    for a in authors:
        if isinstance(a, dict):
            name = " ".join(filter(None, [a.get("given"), a.get("family")])) or a.get("literal")
            if name:
                parts.append(name)
        else:
            parts.append(str(a))
    return ", ".join(parts)


def _build_bib_matches_data(result: dict) -> list[list]:
    """Crossref (or other service) match rows for the references."""
    return [
        [
            m.get("bib_id", ""),
            m.get("title") or "",
            _format_bib_authors(m.get("author")),
            m.get("year") or "",
            m.get("container") or "",
            _doi_link_md(m.get("doi")),
            round(m.get("score", 0) or 0, 2),
        ]
        for m in result.get("bib_matches", [])
    ]


def _build_text_html(result: dict) -> str:
    """Render sentences grouped by section in a scrollable HTML container.

    Figure and table captions show where they are in the text, set apart;
    footnotes go after the body.
    """
    sentences = result.get("text", [])
    sections = result.get("sections", [])
    if not sentences:
        return '<div class="bibr-empty"><p>No text was found in this paper.</p></div>'

    # A caption sentence may sit in no section (the root); show it in the
    # section of its figure or table instead of before everything else.
    caption_section = {
        row.get("text_id"): row.get("section_id")
        for key in ("figure", "table")
        for row in result.get(key) or []
        if row.get("text_id") is not None
    }
    notes = {row.get("text_id") for row in result.get("footnote") or []}
    by_section: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for sent in sentences:
        text_id = sent.get("text_id")
        if text_id in notes:
            continue
        section_id = sent["section_id"]
        if text_id in caption_section and caption_section[text_id] is not None:
            section_id = caption_section[text_id]
        by_section[section_id][sent["paragraph_id"]].append(sent)

    section_map = {s.get("section_id", i): s for i, s in enumerate(sections)}

    parts = []
    # section_id is None for root / front-matter sentences (the schema
    # remaps section 0 → null). Sort those first and never compare None to int.
    for sec_id, paragraphs in sorted(by_section.items(), key=lambda kv: (kv[0] is not None, kv[0])):
        sec = section_map.get(sec_id, {})
        level = sec.get("level", 0)
        if level > 0:
            tag = f"h{min(level + 2, 6)}"
            parts.append(f"<{tag}>{_esc(sec.get('header') or '')}</{tag}>")

        for _pid, sents in sorted(paragraphs.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
            caption = all(s.get("text_id") in caption_section for s in sents)
            joined = "  ".join(_inline_html(s.get("formatted"), s["text"]) for s in sents)
            parts.append(f'<p class="bibr-caption">{joined}</p>' if caption else f"<p>{joined}</p>")

    note_rows = [sent for sent in sentences if sent.get("text_id") in notes]
    if note_rows:
        parts.append("<h4>Footnotes</h4>")
        parts.extend(
            f"<p>{_inline_html(sent.get('formatted'), sent['text'])}</p>" for sent in note_rows
        )

    return f'<div class="bibr-scroll">{chr(10).join(parts)}</div>'


def _build_tables_html(result: dict) -> str:
    """Render extracted tables as HTML, each with its caption, in one scrolling box."""
    tables = result.get("table", [])
    if not tables:
        return '<div class="bibr-empty"><p>No tables were found in this paper.</p></div>'

    parts = ['<div class="bibr-scroll">']
    for tbl in tables:
        # The printed label ("3.1", "S2"); the id is only the table's position.
        name = tbl.get("label") or tbl.get("table_id", "")
        caption = tbl.get("caption")
        if caption:
            heading = _flat(caption)
            # A caption printed with its own label ("Table 2", "Tabel 2:") keeps it.
            own_label = re.match(
                rf"\s*(table|tab\.?)\b|\s*\S+\s*{re.escape(str(name))}\b",
                str(caption),
                re.IGNORECASE,
            )
            if not own_label:
                heading = f"<strong>Table {_esc(str(name))}.</strong> {heading}"
        else:
            heading = f"<strong>Table {_esc(str(name))}</strong>"
        parts.append(f'<figure class="bibr-tableblock"><figcaption>{heading}</figcaption>')

        contents = tbl.get("contents")
        if contents and isinstance(contents, list) and len(contents) > 0:
            headers = contents[0]
            rows = contents[1:]
            html = '<div class="bibr-xscroll"><table><thead><tr>'
            html += "".join(f"<th>{_esc(str(h))}</th>" for h in headers)
            html += "</tr></thead><tbody>"
            for row in rows:
                html += "<tr>" + "".join(f"<td>{_esc(str(c))}</td>" for c in row) + "</tr>"
            html += "</tbody></table></div>"
            parts.append(html)
        else:
            parts.append('<p class="bibr-caption">The cells of this table were not read.</p>')
        parts.append("</figure>")
    parts.append("</div>")
    return "\n".join(parts)


_XREF_KINDS = {
    "bib": "reference",
    "table": "table",
    "figure": "figure",
    "footnote": "footnote",
    "foot": "footnote",
    "supplement": "supplement",
    "supplementary": "supplement",
    "equation": "equation",
    "section": "section",
}


def _build_xrefs_data(result: dict) -> list[list]:
    """In-text citation rows: as printed, what it points to, and its kind."""
    bib = {b.get("bib_id"): b for b in result.get("bib", [])}
    labels = {
        kind: {row.get(f"{kind}_id"): row.get("label") for row in result.get(kind) or []}
        for kind in ("figure", "table")
    }
    rows = []
    for x in result.get("xrefs", []):
        kind = x.get("xref_type", "")
        target = x.get("target_id")
        points_to = ""
        if kind == "bib" and target in bib:
            ref = bib[target]
            points_to = ref.get("title") or ref.get("authors") or f"Reference {target}"
        elif kind in labels and target in labels[kind]:
            points_to = f"{kind.capitalize()} {labels[kind][target] or target}"
        rows.append([x.get("contents") or "", points_to, _XREF_KINDS.get(kind, kind)])
    return rows


def _build_equations_data(result: dict) -> list[list]:
    """Statistics rows, one per sentence: its statistics as printed, then the sentence.

    Statistics reported together (one test's t, p and d) are joined with commas,
    separate groups with semicolons.
    """
    from bibr.export.spreadsheet import printed_statistic

    sentences = {t.get("text_id"): t.get("text") for t in result.get("text", [])}
    by_sentence: dict[Any, dict[Any, list[str]]] = {}
    for e in result.get("eq", []):
        groups = by_sentence.setdefault(e.get("text_id"), {})
        groups.setdefault(e.get("grp_id"), []).append(printed_statistic(e))
    return [
        ["; ".join(", ".join(group) for group in groups.values()), sentences.get(text_id) or ""]
        for text_id, groups in by_sentence.items()
    ]


def _build_links_data(result: dict) -> list[list]:
    """Link rows: the address and the text it is attached to (shown, not linked)."""
    return [[lnk.get("href") or "", lnk.get("link_text") or ""] for lnk in result.get("urls", [])]


def _build_figures_html(result: dict, *, images_enabled: bool) -> str:
    """List the figures with their captions, and their images when extracted."""
    figures = result.get("figure", [])
    if not figures:
        return '<div class="bibr-empty"><p>No figures were found in this paper.</p></div>'

    parts = []
    if not images_enabled and not any(f.get("image") for f in figures):
        parts.append(
            '<p class="bibr-caption">This demo lists the figures and their captions; it '
            "does not extract the images.</p>"
        )
    seen: set[tuple] = set()
    unnamed = 0
    for f in figures:
        label, caption, img = f.get("label"), f.get("caption"), f.get("image")
        if not img and not label and not caption:
            unnamed += 1
            continue
        key = (label, " ".join(str(caption or "").split()))
        if not img and key in seen:
            continue  # the same figure found twice, with nothing new to show
        seen.add(key)
        name = label or f.get("figure_id", "")
        parts.append('<figure class="bibr-figure">')
        if img:
            # v12 exports the image as a data URI that names its media type.
            alt = _flat(caption or f"Figure {name}")
            parts.append(f'<img src="{_esc(img)}" alt="{alt}" />')
        text = _flat(caption) if caption else f"<strong>Figure {_esc(str(name))}</strong>"
        parts.append(f"<figcaption>{text}</figcaption></figure>")
    if unnamed:
        parts.append(
            f'<p class="bibr-caption">{_plural(unnamed, "more figure")} with no label or '
            "caption.</p>"
        )
    return f'<div class="bibr-scroll">{chr(10).join(parts)}</div>'


_STAGE_PROGRESS: dict[str, tuple[float, str]] = {
    "validate": (0.05, "Checking the file…"),
    "docx": (0.10, "Reading the Word file…"),
    "jats": (0.10, "Reading the JATS XML…"),
    "html": (0.10, "Reading the HTML or ePub…"),
    "layout": (0.15, "Finding the page layout…"),
    "native_text": (0.42, "Reading the PDF text…"),
    "ocr": (0.48, "Reading the text with OCR…"),
    "parse": (0.60, "Finding sections and references…"),
    "extract": (0.75, "Extracting the title, authors and references…"),
    "enrich": (0.88, "Looking up references on Crossref…"),
    "export": (0.95, "Writing the results…"),
}

_FIRST_RUN_NOTE = " (first paper: loading models, so this one takes longer)"
_FIRST_RUN_DOWNLOAD_NOTE = (
    " (first paper: downloading and loading models, so this one takes longer)"
)


class _GradioProgress:
    """Bridges bibr's ProgressTracker protocol to the Gradio progress bar.

    *text_layer_only*: the run reads the PDF text layer, so the OCR stage is
    labelled as reading the PDF text. *first_run*: the models load (and, when
    *downloading* is true, download) during this run, so every label says so.
    """

    def __init__(
        self,
        progress: gr.Progress,
        *,
        text_layer_only: bool = False,
        first_run: bool = False,
        downloading: bool = False,
    ):
        self._progress = progress
        self._text_layer_only = text_layer_only
        self._last_desc: str | None = None
        self._context = contextvars.copy_context()
        try:
            self._loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        if not first_run:
            self._suffix = ""
        elif downloading:
            self._suffix = _FIRST_RUN_DOWNLOAD_NOTE
        else:
            self._suffix = _FIRST_RUN_NOTE

    def stage_start(self, name: str, detail: str = "") -> None:  # noqa: ARG002
        if name not in _STAGE_PROGRESS:
            return  # an internal step: keep the last label
        frac, desc = _STAGE_PROGRESS[name]
        if name == "ocr" and self._text_layer_only:
            desc = _STAGE_PROGRESS["native_text"][1]
        full_desc = desc + self._suffix
        # Avoid flashing a duplicate label when ``native_text`` hands off straight
        # into the text-layer ``ocr`` stage (table/formula specialists).
        if name == "ocr" and self._text_layer_only and self._last_desc == full_desc:
            full_desc = "Reading tables and formulas…" + self._suffix
        self._last_desc = full_desc
        self._progress(frac, desc=full_desc)

    def layout_progress(self, done: int, total: int) -> None:
        """Advance the bar smoothly across pages during ``LayoutStage``.

        Called from ``LayoutDetector``'s worker thread, which does not inherit
        Gradio's ``LocalContext`` contextvars; scheduling onto the request loop
        inside the captured context lets Gradio emit live SSE progress updates.
        """
        if total <= 1:
            return
        frac = 0.15 + 0.25 * min(done, total) / total
        desc = f"Finding the page layout… (page {done} of {total}){self._suffix}"
        self._last_desc = desc
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(
                self._context.run, functools.partial(self._progress, frac, desc=desc)
            )
        else:
            self._progress(frac, desc=desc)

    def stage_end(self, name: str) -> None:
        pass

    def ocr_start(self, total_regions: int) -> None:
        pass

    def ocr_region_done(self) -> None:
        pass

    def ocr_end(self) -> None:
        pass


def _effective_refs(refs: str | None, settings, mode: str) -> str:
    """The reference-parse strategy a run in ``mode`` uses, as the status shows it."""
    from bibr.run_mode import LLM_PARSE_STRATEGIES

    strategy = refs or settings.REF_PARSE_STRATEGY or "ner"
    # Standard mode makes no LLM call, so a setting that names one runs as the local parser.
    return "ner" if mode == "standard" and strategy in LLM_PARSE_STRATEGIES else strategy


_LOCAL_LLM_BACKENDS = ("local", "vllm", "vllm-mlx", "rapid-mlx", "llama-cpp", "llmster")


def _build_status_summary(ocr_backend: str | None, mode: str, llm_backend: str | None) -> str:
    """One plain sentence on how this demo reads papers, for under the header."""
    if mode == "standard":
        how = "**Standard mode** uses no LLM for metadata"
    elif llm_backend in _LOCAL_LLM_BACKENDS:
        how = "**XL mode:** local models, plus a language model running on this machine"
    else:
        how = (
            "**XL mode:** local models, plus a cloud language model for what they are "
            "unsure of (parts of the paper's text are sent to it)"
        )
    if ocr_backend == "text-layer":
        reading = "PDFs need selectable text"
    elif ocr_backend in {"anthropic", "gemini", "openai"}:
        reading = f"Page images are sent to the `{ocr_backend}` OCR service"
    elif ocr_backend in {"paddle-http", "glm-http", "serve-http"}:
        reading = "Page images are sent to the configured OCR server"
    elif ocr_backend:
        reading = "scanned pages are read with OCR"
    else:
        reading = ""
    return f"{how}. {reading[:1].upper() + reading[1:]}." if reading else f"{how}."


def _display_url(raw: str | None) -> str | None:
    """*raw* for the settings panel, without a user name, a password or a query.

    The address can be wrong or lack its scheme, so it is cut as text and not parsed.
    """
    scheme, separator, rest = str(raw or "").strip().rpartition("://")
    address = re.split(r"[?#]", rest.rpartition("@")[2], maxsplit=1)[0]
    return f"{scheme}{separator}{address}" if address else None


def _active_preset_label(pipeline_state: Mapping[str, Any]) -> str | None:
    shown = pipeline_state.get("preset_shown")
    if shown and shown != "(current .env)":
        return str(shown)
    return None


def _build_status_md(
    ocr_backend: str | None,
    llm_provider: str,
    llm_model: str,
    refs_strategy: str = "llm",
    llm_backend: str | None = None,
    mode: str = "xl",
    *,
    llm_base_url: str | None = None,
    ocr_base_url: str | None = None,
    crossref_enrich: bool | None = None,
    preset: str | None = None,
) -> str:
    """The settings this demo runs with, for the "Settings in use" panel."""
    if mode == "standard":
        mode_line = "standard (no LLM for metadata)"
        llm = "none in standard mode"
    else:
        mode_line = "xl (an LLM checks uncertain fields)"
        backend = f" via `{llm_backend}`" if llm_backend else ""
        llm = f"`{llm_provider}/{llm_model}`{backend}"
        clean_llm_url = _display_url(llm_base_url)
        if clean_llm_url:
            llm = f"{llm} at `{clean_llm_url}`"
    if ocr_backend == "text-layer":
        reading = "the PDF text layer (`text-layer`), no OCR"
    elif not ocr_backend:
        reading = "OCR with the default backend for this machine"
    else:
        reading = f"OCR with `{ocr_backend}`"
        clean_ocr_url = _display_url(ocr_base_url)
        if clean_ocr_url:
            reading = f"{reading} at `{clean_ocr_url}`"
    refs = "the local model" if refs_strategy == "ner" else "the LLM"
    lines = [
        f"- **Mode:** {mode_line}",
        f"- **PDF text:** {reading}",
        f"- **Language model (LLM):** {llm}",
        f"- **Reference parsing:** {refs} (`{refs_strategy}`)",
    ]
    if crossref_enrich is not None:
        lines.append(f"- **Crossref enrichment:** {'on' if crossref_enrich else 'off'}")
    if preset:
        lines.append(f"- **Preset:** `{preset}`")
    return "\n".join(lines)


def _status_md_for(
    settings,
    *,
    ocr_backend: str | None,
    llm_backend: str | None,
    refs: str | None,
    mode: str,
    preset: str | None = None,
) -> str:
    """Build the Settings-in-use panel from *settings* and effective pipeline state."""
    llm_opts = getattr(settings, "llm", None)
    llm_provider = getattr(llm_opts, "provider", "")
    llm_model = getattr(llm_opts, "model", "")
    llm_base_url = getattr(llm_opts, "base_url", None)
    if not llm_base_url and llm_provider == "ollama":
        llm_base_url = getattr(llm_opts, "ollama_base_url", None)
    ocr_base_url: str | None = None
    if ocr_backend in {"paddle-http", "glm-http", "serve-http"}:
        ocr_base_url = getattr(settings, "OCR_BASE_URL", None)
    elif ocr_backend in {"openai", "gemini", "anthropic"}:
        ocr_base_url = getattr(getattr(settings, "ocr_vision", None), "base_url", None)
    crossref_opts = getattr(settings, "crossref", None)
    crossref_enrich = (
        bool(getattr(crossref_opts, "enrich", False)) if crossref_opts is not None else None
    )
    return _build_status_md(
        ocr_backend,
        llm_provider,
        llm_model,
        _effective_refs(refs, settings, mode),
        llm_backend,
        mode,
        llm_base_url=llm_base_url,
        ocr_base_url=ocr_base_url,
        crossref_enrich=crossref_enrich,
        preset=preset,
    )


def _pending_demo_downloads(
    settings,
    *,
    ocr_backend: str | None,
    llm_backend: str | None,
    refs: str | None,
    mode: str,
) -> list[tuple[str, str, str]]:
    """Models not yet in the local Hugging Face cache for the demo's current mode.

    Offline cache inspection only (never fetches anything); errors degrade to
    an empty list because the notice is advisory.
    """
    from pathlib import Path
    from types import SimpleNamespace

    from bibr.local.cli.dry_run import pending_downloads

    resolved_llm = "cloud" if mode == "standard" else (llm_backend or settings.llm.backend)
    config = SimpleNamespace(
        ref_seg=None,
        refs=refs,
        mode=mode,
        no_llm=False,
        uses_llm=mode != "standard",
        llm_backend=resolved_llm,
        ocr_backend=ocr_backend or "text-layer",
        ocr_model=None,
        ocr_profile=None,
    )
    try:
        return pending_downloads(config, [Path("paper.pdf")])  # type: ignore[arg-type]
    except Exception:  # noqa: BLE001 — advisory notice must never break the demo
        return []


def _build_first_run_notice(pending: list[tuple[str, str, str]], *, warm: bool = False) -> str:
    """Upfront notice explaining why the first paper takes longer, or empty once warm."""
    if warm:
        return ""
    if pending:
        from bibr.local.cli.dry_run import download_total
        from bibr.utils.hf_cache import FETCH_MODELS_HINT, hub_offline

        if hub_offline():
            count = len(pending)
            noun = "model is" if count == 1 else "models are"
            return (
                f"**First paper notice:** {count} {noun} not in the local cache and "
                f"`HF_HUB_OFFLINE` is set, so nothing can be downloaded. {FETCH_MODELS_HINT}"
            )
        total = download_total([status for *_, status in pending])
        return (
            f"**First paper takes longer:** the first run downloads {total} from "
            "Hugging Face and loads them into memory. They are cached locally, so "
            "later papers run much faster."
        )
    return (
        "**First paper takes longer:** models load into memory on the first run; "
        "later papers reuse them."
    )


def _mode_toggle_state(
    settings,
    *,
    llm_backend: str | None,
    current_mode: str,
    locked_standard: bool,
    zerogpu: bool = False,
) -> tuple[bool, str]:
    """Return ``(interactive, info_text)`` for the demo's Standard/XL mode toggle."""
    from bibr.run_mode import llm_configured

    if locked_standard:
        return (
            False,
            "Started with --standard (no LLM calls). Restart without --standard to switch modes.",
        )
    if zerogpu:
        # The GPU worker gets the mode of the start (gpu_config), whatever the page says.
        return (False, "This demo reads papers on ZeroGPU in the mode it was started with.")
    if not llm_configured(settings, llm_backend) and current_mode == "standard":
        return (
            False,
            "XL mode needs an LLM — run `bibr setup` or set an API key to enable it.",
        )
    return (
        True,
        "Standard extracts metadata locally. XL uses the configured LLM to check uncertain fields.",
    )


async def _switch_demo_mode(
    target_mode: str,
    *,
    settings,
    pipeline_state: dict[str, Any],
    pipeline_factory,
    refs: str | None,
) -> str:
    """Switch the demo between ``standard`` and ``xl`` mode, atomically replacing the pipeline."""
    from bibr.run_mode import LLM_PARSE_STRATEGIES, llm_configured, normalize_mode

    norm_target = normalize_mode(target_mode)
    if norm_target not in ("standard", "xl"):
        raise ValueError(f"Unknown run mode {target_mode!r}. Expected 'standard' or 'xl'.")
    target_mode = norm_target
    if target_mode == "xl" and pipeline_state.get("locked_standard"):
        raise ValueError("This demo was started with --standard, so XL mode is disabled.")
    if (
        target_mode == "xl"
        and not llm_configured(settings, pipeline_state.get("llm_backend"))
        and pipeline_state.get("explicit_mode") != "xl"
    ):
        raise ValueError("XL mode needs an LLM — run `bibr setup` or set an API key to enable it.")

    current_mode = getattr(pipeline_state["pipeline"], "mode", None)
    if current_mode == target_mode:
        effective_ocr = pipeline_state["ocr_backend"]
        effective_backend = getattr(
            pipeline_state["pipeline"],
            "llm_backend",
            pipeline_state.get("llm_backend") or settings.llm.backend,
        )
        return _status_md_for(
            settings,
            ocr_backend=effective_ocr,
            llm_backend=effective_backend,
            refs=refs,
            mode=target_mode,
            preset=_active_preset_label(pipeline_state),
        )

    base_ocr = pipeline_state.get("base_ocr_backend", pipeline_state["ocr_backend"])
    new_llm = (
        None
        if target_mode == "standard"
        else (pipeline_state.get("llm_backend") or settings.llm.backend)
    )
    effective_ref_arg = None if target_mode == "standard" and refs in LLM_PARSE_STRATEGIES else refs
    replacement = pipeline_factory(
        memory_mode=pipeline_state["memory_mode"],
        ocr_backend=base_ocr,
        llm_backend=new_llm,
        ref_parse_strategy=effective_ref_arg,
        mode=target_mode,
    )

    old_pipeline = pipeline_state["pipeline"]
    effective_ocr = getattr(replacement, "ocr_backend", None) or base_ocr
    pipeline_state["pipeline"] = replacement
    pipeline_state["ocr_backend"] = effective_ocr
    pipeline_state["warm"] = False
    pipeline_state["loop"] = asyncio.get_running_loop()
    pipeline_state["settings_version"] = int(pipeline_state.get("settings_version", 0)) + 1
    if "preset_shown" in pipeline_state:
        pipeline_state["preset_shown"] = None

    try:
        await old_pipeline.aclose()
    except Exception:  # noqa: BLE001 — replacement is live; cleanup stays best-effort
        logger.warning("Previous demo pipeline cleanup failed", exc_info=True)

    new_mode = getattr(replacement, "mode", target_mode)
    effective_backend = getattr(replacement, "llm_backend", new_llm)
    return _status_md_for(
        settings,
        ocr_backend=effective_ocr,
        llm_backend=effective_backend,
        refs=refs,
        mode=new_mode,
        preset=_active_preset_label(pipeline_state),
    )


async def _replace_demo_pipeline_with_preset(
    name: str,
    *,
    manager,
    settings,
    pipeline_state: dict[str, Any],
    pipeline_factory,
    normalize_ocr_backend,
    refs: str | None,
    on_commit: Callable[[], None] | None = None,
) -> str:
    """Apply one preset, atomically replace the demo pipeline, and close the old one."""
    from bibr.ocr.registry import ocr_route_chosen

    def apply() -> str | None:
        unknown = manager.apply_to_settings(name, settings)
        if unknown:
            logger.warning("Preset %s has unknown settings: %s", name, ", ".join(sorted(unknown)))
        # A preset that names no OCR route leaves it unchosen, so a standard run
        # reads the PDF text layer as it does without a preset.
        return normalize_ocr_backend(settings.ocr.backend) if ocr_route_chosen(settings) else None

    return await _swap_demo_pipeline(
        apply,
        settings=settings,
        pipeline_state=pipeline_state,
        pipeline_factory=pipeline_factory,
        refs=refs,
        on_commit=on_commit,
    )


class _InitialSettings(TypedDict):
    settings: dict[str, Any]
    fields_set: NotRequired[set[str]]
    ocr_backend: str | None


async def _restore_demo_pipeline(
    initial: _InitialSettings,
    *,
    settings,
    pipeline_state: dict[str, Any],
    pipeline_factory,
    refs: str | None,
    on_commit: Callable[[], None] | None = None,
) -> str:
    """Put back the settings the demo started with and rebuild its pipeline on them.

    *initial* holds the settings (``vars`` of the singleton) and the OCR backend
    the demo was started with (``None`` when it chose no OCR route), both
    captured when the demo was created. "(current .env)" after a preset must
    undo the preset, not only the status line.
    """

    def apply() -> str | None:
        vars(settings).clear()
        vars(settings).update(copy.deepcopy(initial["settings"]))
        if "fields_set" in initial:
            target = settings._get() if hasattr(settings, "_get") else settings
            if hasattr(target, "__pydantic_fields_set__"):
                object.__setattr__(target, "__pydantic_fields_set__", set(initial["fields_set"]))
        return initial["ocr_backend"]

    return await _swap_demo_pipeline(
        apply,
        settings=settings,
        pipeline_state=pipeline_state,
        pipeline_factory=pipeline_factory,
        refs=refs,
        on_commit=on_commit,
    )


async def _swap_demo_pipeline(
    apply,
    *,
    settings,
    pipeline_state: dict[str, Any],
    pipeline_factory,
    refs: str | None,
    on_commit: Callable[[], None] | None = None,
) -> str:
    """Change *settings* with *apply*, replace the demo pipeline, and close the old one.

    *apply* mutates *settings* and returns the OCR backend for the new pipeline,
    or ``None`` when no OCR route is chosen (the pipeline then picks one).
    """
    settings_snapshot = copy.deepcopy(vars(settings))
    fields_set_snapshot = (
        set(settings.model_fields_set) if hasattr(settings, "model_fields_set") else None
    )
    try:
        new_ocr = apply()
        new_llm = pipeline_state["llm_backend"] or settings.llm.backend
        replacement = pipeline_factory(
            memory_mode=pipeline_state["memory_mode"],
            ocr_backend=new_ocr,
            llm_backend=new_llm,
            ref_parse_strategy=refs,
            # Only an explicit --standard / --xl is carried over; otherwise the
            # replacement resolves it afresh from the preset's settings.
            **({"mode": pipeline_state["mode"]} if pipeline_state.get("mode") else {}),
        )
    except Exception:
        # apply_to_settings mutates the singleton incrementally. If validation
        # or replacement construction fails, keep the old pipeline and restore
        # its matching configuration instead of leaving a half-applied preset.
        vars(settings).clear()
        vars(settings).update(settings_snapshot)
        if fields_set_snapshot is not None:
            target = settings._get() if hasattr(settings, "_get") else settings
            if hasattr(target, "__pydantic_fields_set__"):
                object.__setattr__(target, "__pydantic_fields_set__", fields_set_snapshot)
        raise

    old_pipeline = pipeline_state["pipeline"]
    # The route the pipeline resolved: the text layer for a standard run with no OCR
    # route chosen, else the chosen or platform-default backend.
    effective_ocr = getattr(replacement, "ocr_backend", None) or new_ocr
    pipeline_state["pipeline"] = replacement
    pipeline_state["ocr_backend"] = effective_ocr
    pipeline_state["loop"] = asyncio.get_running_loop()
    pipeline_state["settings_version"] = int(pipeline_state.get("settings_version", 0)) + 1
    if on_commit is not None:
        on_commit()

    try:
        await old_pipeline.aclose()
    except Exception:  # noqa: BLE001 — replacement is live; cleanup stays best-effort
        logger.warning("Previous demo pipeline cleanup failed", exc_info=True)

    new_mode = getattr(replacement, "mode", "full")
    effective_backend = getattr(replacement, "llm_backend", new_llm)
    return _status_md_for(
        settings,
        ocr_backend=effective_ocr,
        llm_backend=effective_backend,
        refs=refs,
        mode=new_mode,
        preset=_active_preset_label(pipeline_state),
    )


class _ClosePipeline(Protocol):
    def __call__(self, timeout: float = ...) -> None: ...


class _LocalDemo(gr.Blocks):
    """Gradio app with the startup and shutdown hooks used by ``bibr demo``."""

    aclose_pipeline: Callable[[], Awaitable[None]]
    close_pipeline: _ClosePipeline
    status_summary: str
    first_run_notice: str
    public_notice: str | None
    zerogpu_enabled: bool
    warm_up_seconds: float | None
    warmup_done: threading.Event
    start_background_warmup: Callable[[], bool]


def create_local_demo(
    ocr_backend: str | None = None,
    memory_mode: MemoryMode | None = None,
    llm_backend: str | None = None,
    presets_enabled: bool = False,
    refs: RefParseStrategy | None = None,
    mode: str | None = None,
    defer_warmup: bool = False,
) -> _LocalDemo:
    """Create a Gradio demo that runs the bibr pipeline locally.

    ``mode`` is ``"standard"`` (local models only, no LLM call and no key),
    ``"xl"`` (adds OCR and the configured LLM) or ``None``/``"auto"``
    (``PIPELINE_MODE``, which defaults to ``"standard"``).
    """
    from bibr.config import Settings
    from bibr.local.cli import normalize_ocr_backend
    from bibr.local.pipeline import LocalPipeline
    from bibr.run_mode import LLM_PARSE_STRATEGIES, normalize_mode, resolve_run_mode

    mode = normalize_mode(mode)
    # Read first, so a bad DEMO_* setting fails before models load.
    cache_lifetime = _cache_lifetime()
    _max_file_size_mb()
    max_pages = _max_pages()
    queue_max_size = _queue_max_size()
    public_notice = _public_notice()
    warmup_mode = _warmup_mode()
    zerogpu_requested = _zerogpu_enabled()
    zerogpu_duration = _zerogpu_duration()
    zerogpu_decorator = _resolve_zerogpu_decorator(
        enabled=zerogpu_requested, duration=zerogpu_duration
    )
    zerogpu_active = zerogpu_decorator is not None
    # Under ZeroGPU, keep memory_mode explicit so LocalPipeline.__init__ never
    # probes CUDA/onnxruntime in the parent CPU process before @spaces.GPU forks.
    if zerogpu_active and memory_mode is None:
        memory_mode = "balanced"
    # No --ocr stays unset: the pipeline then reads the PDF text layer in standard
    # mode unless OCR_BACKEND, OCR_MODEL or OCR_PROFILE names a route, and takes
    # the platform default OCR backend otherwise.
    ocr_backend = normalize_ocr_backend(ocr_backend) if ocr_backend else None

    if cache_lifetime is None and "ocr" not in Settings.cache.model_fields_set:
        # Demo users repeatedly re-run the same PDF while poking at the UI;
        # skipping OCR inference on repeat runs is a better default here than
        # in the batch pipeline, where silently caching results is unwanted.
        # Only when the demo keeps its files: the cache keeps each paper's OCR
        # text with no expiry, so a demo that deletes uploads leaves it off.
        Settings.cache.ocr = True
        logger.info("Local demo — enabling OCR disk cache (CACHE_OCR) by default")

    # Like `bibr chew`: --llm or --refs llm opt into XL mode when mode is not
    # locked to standard, and in an explicit standard mode they are refused.
    llm_flags = [f"--llm {llm_backend}"] if llm_backend else []
    if refs in LLM_PARSE_STRATEGIES:
        llm_flags.append(f"--refs {refs}")
    run_mode = resolve_run_mode(
        Settings, explicit=mode, llm_backend=llm_backend, llm_flags=llm_flags
    )

    # Figure base64 images are only emitted when FIGURE_IMAGES is on; without
    # them a "no images" download would be identical to the full one, so we
    # only offer the second button when figures are actually present.
    figures_enabled = bool(Settings.FIGURE_IMAGES)

    pipeline = LocalPipeline(
        memory_mode=memory_mode,
        ocr_backend=ocr_backend,
        llm_backend=llm_backend,
        ref_parse_strategy=refs,
        mode=run_mode,
    )
    # What the pipeline resolved, for the log and the status line.
    effective_ocr = getattr(pipeline, "ocr_backend", None) or ocr_backend
    locked_standard = mode == "standard"
    pipeline_state: dict[str, Any] = {
        "pipeline": pipeline,
        "ocr_backend": effective_ocr,
        "base_ocr_backend": ocr_backend,
        "memory_mode": memory_mode,
        "llm_backend": llm_backend,
        # What the user asked for, not what it resolved to: a preset that
        # configures XL switches an unpinned demo into XL mode.
        "mode": None if mode == "auto" else mode,
        "explicit_mode": None if mode == "auto" else mode,
        "locked_standard": locked_standard,
        "settings_version": 0,
    }
    pipeline_lock = asyncio.Lock()
    logger.info(
        "Local pipeline ready (mode=%s, ocr=%s, llm=%s, memory=%s)",
        run_mode,
        effective_ocr,
        "none" if run_mode == "standard" else llm_backend or Settings.llm.backend,
        getattr(pipeline, "memory_mode", memory_mode),
    )
    status_md = _status_md_for(
        Settings,
        ocr_backend=effective_ocr,
        llm_backend=getattr(
            pipeline_state["pipeline"], "llm_backend", llm_backend or Settings.llm.backend
        ),
        refs=refs,
        mode=run_mode,
    )

    effective_llm_backend = getattr(
        pipeline_state["pipeline"], "llm_backend", llm_backend or Settings.llm.backend
    )
    status_summary = _build_status_summary(effective_ocr, run_mode, effective_llm_backend)
    pipeline_state["loop"] = None  # the event loop the runs use, once one has run
    pipeline_state["warm"] = False  # models load during the first run
    pipeline_state["warming"] = False
    warmup_done = threading.Event()
    warmup_done.set()
    warm_up_seconds: float | None = None
    if warmup_mode != "off" and zerogpu_active:
        # The process that serves the page must not load a model before ZeroGPU forks it.
        logger.info("DEMO_WARMUP is ignored with DEMO_ZEROGPU: the GPU worker loads the models")
    elif warmup_mode != "off" and run_mode != "standard":
        logger.info("DEMO_WARMUP is ignored in XL mode: it would start the OCR and LLM routes")
    elif warmup_mode == "sync":
        try:
            warm_up_seconds = _warm_up_pipeline(
                pipeline, text_layer_route=(effective_ocr == "text-layer")
            )
        except Exception:  # noqa: BLE001 — the first paper loads the models instead
            logger.warning("The demo could not load its models ahead of time", exc_info=True)
        else:
            pipeline_state["warm"] = True
            logger.info("Models loaded ahead of the first paper in %.1fs", warm_up_seconds)
    elif warmup_mode == "background":
        warmup_done.clear()
        pipeline_state["warming"] = True
    limit_mb = _max_file_size_mb()

    def _current_mode() -> str:
        return getattr(pipeline_state["pipeline"], "mode", run_mode)

    def _current_pending() -> list[tuple[str, str, str]]:
        current = pipeline_state["pipeline"]
        cur_mode = getattr(current, "mode", run_mode)
        cur_llm = getattr(current, "llm_backend", llm_backend or Settings.llm.backend)
        return _pending_demo_downloads(
            Settings,
            ocr_backend=pipeline_state["ocr_backend"],
            llm_backend=cur_llm,
            refs=refs,
            mode=cur_mode,
        )

    def _notice_text() -> str:
        if pipeline_state["warm"] or pipeline_state["warming"]:
            return ""
        return _build_first_run_notice(_current_pending(), warm=False)

    def _notice_update():
        text = _notice_text()
        return gr.Markdown(value=text, visible=bool(text))

    initial_notice = _notice_text()
    can_toggle, mode_info = _mode_toggle_state(
        Settings,
        llm_backend=llm_backend,
        current_mode=run_mode,
        locked_standard=locked_standard,
        zerogpu=zerogpu_active,
    )
    # On a public hosted demo whose mode is fixed (e.g. a Standard-mode Space),
    # hide the disabled local-CLI mode toggle so the uploader sits above the fold.
    show_mode_toggle = bool(can_toggle or not public_notice)

    demo = _LocalDemo(title="bibr demo", delete_cache=cache_lifetime)
    with demo:
        gr.HTML(_HEADER_HTML, elem_classes="bibr-header", apply_default_css=False)
        status_line = gr.Markdown(status_summary, elem_classes="bibr-status")
        first_run_notice = gr.Markdown(
            initial_notice,
            visible=bool(initial_notice),
            elem_classes="bibr-notice",
        )
        mode_toggle = gr.Radio(
            choices=[
                ("Standard (local models)", "standard"),
                ("XL (OCR + LLM)", "xl"),
            ],
            value=run_mode,
            label="Extraction mode",
            info=mode_info,
            interactive=can_toggle,
            visible=show_mode_toggle,
            elem_classes="bibr-mode",
        )

        def _summary_now() -> str:
            current = pipeline_state["pipeline"]
            return _build_status_summary(
                pipeline_state["ocr_backend"],
                getattr(current, "mode", run_mode),
                getattr(current, "llm_backend", None),
            )

        def _mode_toggle_update():
            cur_mode = _current_mode()
            interactive, info = _mode_toggle_state(
                Settings,
                llm_backend=pipeline_state["llm_backend"],
                current_mode=cur_mode,
                locked_standard=pipeline_state["locked_standard"],
                zerogpu=zerogpu_active,
            )
            return gr.Radio(
                value=cur_mode,
                interactive=interactive,
                info=info,
                visible=bool(interactive or not public_notice),
            )

        sample_btn, file_input, run_btn = _paper_actions(
            limit_mb=limit_mb, max_pages=max_pages, public_notice=public_notice
        )

        with gr.Accordion("Settings in use", open=False):
            status_display = gr.Markdown(status_md)
            if not public_notice:
                gr.Markdown(
                    "These are set when the demo starts; `bibr demo --help` lists the options.",
                    elem_classes="bibr-hint",
                )

            preset_dropdown = None
            switch_preset_fn = None
            if presets_enabled:
                from bibr.presets import PresetManager, effective_env_file

                manager = PresetManager()
                preset_names = manager.list_presets()

                if not preset_names:
                    logger.warning("--presets: no saved presets to switch between")
                    gr.Markdown(
                        "No presets are saved, so there is nothing to switch to. Save one "
                        "with `bibr preset save NAME` and restart the demo.",
                        elem_classes="bibr-hint",
                    )
                else:
                    env_file = effective_env_file()
                    active = manager.get_active(env_file) if env_file is not None else None
                    pipeline_state["preset_shown"] = (
                        active if active in preset_names else "(current .env)"
                    )
                    # What "(current .env)" goes back to after a preset.
                    initial: _InitialSettings = {
                        "settings": copy.deepcopy(vars(Settings)),
                        "fields_set": set(Settings.model_fields_set),
                        "ocr_backend": ocr_backend,
                    }
                    preset_dropdown = gr.Dropdown(
                        choices=["(current .env)"] + preset_names,
                        value=pipeline_state["preset_shown"],
                        label="Configuration preset",
                        info=(
                            "This demo reads papers on ZeroGPU with the configuration "
                            "it was started with."
                            if zerogpu_active
                            else None
                        ),
                        interactive=not zerogpu_active,
                    )

                    async def _switch_preset(name):
                        if zerogpu_active:
                            return _details_now()
                        normalized = name if name else "(current .env)"
                        try:
                            async with pipeline_lock:
                                if normalized == pipeline_state["preset_shown"]:
                                    return _details_now()
                                if normalized == "(current .env)":
                                    if (
                                        pipeline_state.get("preset") is None
                                        and pipeline_state["preset_shown"] is not None
                                    ):
                                        pipeline_state["preset_shown"] = "(current .env)"
                                        return _details_now()

                                    def _commit_restore() -> None:
                                        pipeline_state["preset"] = None
                                        pipeline_state["preset_shown"] = "(current .env)"
                                        pipeline_state["base_ocr_backend"] = initial["ocr_backend"]
                                        pipeline_state["warm"] = False

                                    return await _restore_demo_pipeline(
                                        initial,
                                        settings=Settings,
                                        pipeline_state=pipeline_state,
                                        pipeline_factory=LocalPipeline,
                                        refs=refs,
                                        on_commit=_commit_restore,
                                    )
                                from bibr.ocr.registry import ocr_route_chosen

                                def _commit_preset() -> None:
                                    pipeline_state["preset"] = normalized
                                    pipeline_state["preset_shown"] = normalized
                                    pipeline_state["base_ocr_backend"] = (
                                        normalize_ocr_backend(Settings.ocr.backend)
                                        if ocr_route_chosen(Settings)
                                        else None
                                    )
                                    pipeline_state["warm"] = False

                                return await _replace_demo_pipeline_with_preset(
                                    normalized,
                                    manager=manager,
                                    settings=Settings,
                                    pipeline_state=pipeline_state,
                                    pipeline_factory=LocalPipeline,
                                    normalize_ocr_backend=normalize_ocr_backend,
                                    refs=refs,
                                    on_commit=_commit_preset,
                                )
                        except Exception as e:
                            raise gr.Error(f"Failed to apply preset: {e}") from e

                    switch_preset_fn = _switch_preset

        def _details_now() -> str:
            current = pipeline_state["pipeline"]
            cur_mode = _current_mode()
            return _status_md_for(
                Settings,
                ocr_backend=pipeline_state["ocr_backend"],
                llm_backend=getattr(current, "llm_backend", llm_backend or Settings.llm.backend),
                refs=refs,
                mode=cur_mode,
                preset=_active_preset_label(pipeline_state),
            )

        # Keep the initial panel consistent with _details_now() when an active preset
        # was detected at startup.
        status_display.value = _details_now()

        settings_version_state = (
            None if zerogpu_active else gr.State(value=pipeline_state["settings_version"])
        )
        settings_shown: list[Any] = [status_line, status_display, mode_toggle]
        if preset_dropdown is not None:
            settings_shown.append(preset_dropdown)
        if settings_version_state is not None:
            settings_shown.append(settings_version_state)

        def _settings_now() -> dict:
            """What the page says about the settings, which are the same for everyone."""
            updates: dict[Any, Any] = {
                status_line: _summary_now(),
                status_display: _details_now(),
                mode_toggle: _mode_toggle_update(),
            }
            if preset_dropdown is not None:
                updates[preset_dropdown] = gr.update(
                    value=pipeline_state["preset_shown"],
                    interactive=not zerogpu_active,
                )
            if settings_version_state is not None:
                updates[settings_version_state] = pipeline_state["settings_version"]
            return updates

        if preset_dropdown is not None and switch_preset_fn is not None:
            # The details, then the summary, mode toggle, version state, and cold-start notice.
            preset_dropdown.input(
                fn=switch_preset_fn,
                inputs=[preset_dropdown],
                outputs=[status_display],
                api_visibility="private",
            ).then(
                fn=lambda: {**_settings_now(), first_run_notice: _notice_update()},
                outputs=[*settings_shown, first_run_notice],
                show_progress="hidden",
                api_visibility="private",
            )

        async def _on_mode_change(selected_mode):
            if zerogpu_active:
                return {**_settings_now(), first_run_notice: _notice_update()}
            try:
                async with pipeline_lock:
                    await _switch_demo_mode(
                        selected_mode,
                        settings=Settings,
                        pipeline_state=pipeline_state,
                        pipeline_factory=LocalPipeline,
                        refs=refs,
                    )
                    return {**_settings_now(), first_run_notice: _notice_update()}
            except Exception as e:
                raise gr.Error(f"Failed to switch mode: {e}") from e

        # Every page load gets the page as it was built at the start, but a switch
        # since then holds for everyone. Outside the queue, whose places are for papers.
        async def _on_page_load():
            return {**_settings_now(), first_run_notice: _notice_update()}

        demo.load(
            fn=_on_page_load,
            outputs=[*settings_shown, first_run_notice],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

        mode_toggle.input(
            fn=_on_mode_change,
            inputs=[mode_toggle],
            outputs=[*settings_shown, first_run_notice],
            show_progress="hidden",
            api_visibility="private",
        )

        result_card = gr.HTML(
            "", elem_classes="bibr-result", apply_default_css=False, js_on_load=_RESULT_JS
        )
        with gr.Row(visible=False, elem_classes="bibr-downloads") as downloads_row:
            dl_json = gr.DownloadButton("Download JSON", size="md", variant="primary")
            dl_json_noimg = (
                gr.DownloadButton("JSON without images", size="md") if figures_enabled else None
            )
            dl_bib = gr.DownloadButton("BibTeX", size="md", min_width=100)
            dl_ris = gr.DownloadButton("RIS", size="md", min_width=100)
            dl_data = gr.DownloadButton("Parquet (.zip)", size="md")
        with gr.Accordion("Notes on this extraction", open=True, visible=False) as notes_box:
            notes_md = gr.Markdown()

        with gr.Tabs(visible=False) as result_tabs:
            with gr.Tab("References"):
                refs_empty = gr.Markdown(
                    "No references were found in this paper.",
                    visible=False,
                    elem_classes="bibr-empty",
                )
                refs_table = gr.Dataframe(
                    headers=["#", "Title", "Authors", "Year", "Venue", "DOI"],
                    datatype=["number", "str", "str", "str", "str", "markdown"],
                    column_widths=["48px", "380px", "250px", "64px", "180px", "200px"],
                    wrap=True,
                    max_height=600,
                    show_search="search",
                    interactive=False,
                    show_label=False,
                    elem_classes="bibr-table",
                )
                with gr.Accordion("Crossref matches", open=False, visible=False) as matches_box:
                    matches_table = gr.Dataframe(
                        headers=["#", "Title", "Authors", "Year", "Venue", "DOI", "Score"],
                        datatype=["number", "str", "str", "str", "str", "markdown", "number"],
                        column_widths=["48px", "330px", "220px", "64px", "160px", "200px", "72px"],
                        wrap=True,
                        max_height=500,
                        interactive=False,
                        show_label=False,
                        elem_classes="bibr-table",
                    )
            with gr.Tab("Full text"):
                text_html = gr.HTML()
            with gr.Tab("Tables & figures"):
                with gr.Row():
                    dl_tables_csv = gr.DownloadButton(
                        "Download these tables as CSV (.zip)",
                        size="sm",
                        visible=False,
                        scale=0,
                        min_width=300,
                    )
                tables_html = gr.HTML()
                gr.Markdown("### Figures")
                figures_html = gr.HTML()
            with gr.Tab("Authors & sections"):
                gr.Markdown("### Authors")
                authors_empty = gr.Markdown(
                    "No authors were found.", visible=False, elem_classes="bibr-empty"
                )
                authors_table = gr.Dataframe(
                    headers=["Name", "Affiliation", "ORCID", "Email", "Corresponding author"],
                    datatype=["str"] * 5,
                    column_widths=["200px", "400px", "170px", "220px", "130px"],
                    wrap=True,
                    interactive=False,
                    show_label=False,
                    elem_classes="bibr-table",
                )
                gr.Markdown("### Sections")
                sections_empty = gr.Markdown(
                    "No section headings were found.", visible=False, elem_classes="bibr-empty"
                )
                sections_table = gr.Dataframe(
                    headers=["Heading", "Level", "Read as"],
                    datatype=["str", "number", "str"],
                    column_widths=["760px", "80px", "240px"],
                    wrap=True,
                    interactive=False,
                    show_label=False,
                    elem_classes="bibr-table",
                )
            with gr.Tab("More"):
                gr.Markdown(
                    "### In-text citations\nWhere the text cites a reference, figure or table."
                )
                xrefs_empty = gr.Markdown(
                    "No in-text citations were found.", visible=False, elem_classes="bibr-empty"
                )
                xrefs_table = gr.Dataframe(
                    headers=["In the text", "Refers to", "Kind"],
                    datatype=["str", "str", "str"],
                    column_widths=["320px", "640px", "140px"],
                    wrap=True,
                    interactive=False,
                    show_label=False,
                    elem_classes="bibr-table",
                )
                gr.Markdown(
                    "### Statistics\nTest results reported in the text, such as t(28) = 2.10."
                )
                with gr.Row():
                    dl_statistics_csv = gr.DownloadButton(
                        "Download these statistics as CSV",
                        size="sm",
                        visible=False,
                        scale=0,
                        min_width=300,
                    )
                eq_empty = gr.Markdown(
                    "No statistics were found.", visible=False, elem_classes="bibr-empty"
                )
                equations_table = gr.Dataframe(
                    headers=["Statistics", "Sentence"],
                    datatype=["str", "str"],
                    column_widths=["320px", "780px"],
                    wrap=True,
                    interactive=False,
                    show_label=False,
                    elem_classes="bibr-table",
                )
                gr.Markdown("### Links")
                links_empty = gr.Markdown(
                    "No links were found.", visible=False, elem_classes="bibr-empty"
                )
                links_table = gr.Dataframe(
                    headers=["Address", "Link text"],
                    datatype=["str", "str"],
                    column_widths=["640px", "460px"],
                    wrap=True,
                    interactive=False,
                    show_label=False,
                    elem_classes="bibr-table",
                )
                with gr.Accordion("The full bibr JSON", open=False):
                    json_view = gr.JSON(show_label=False)

        downloads = {
            "json": dl_json,
            "json_no_images": dl_json_noimg,
            "bibtex": dl_bib,
            "ris": dl_ris,
            "data_tables": dl_data,
            "tables_csv": dl_tables_csv,
            "statistics_csv": dl_statistics_csv,
        }
        download_buttons = [b for b in downloads.values() if b is not None]
        result_outputs = [
            first_run_notice,
            result_card,
            downloads_row,
            *download_buttons,
            notes_box,
            notes_md,
            result_tabs,
            refs_empty,
            refs_table,
            matches_box,
            matches_table,
            text_html,
            tables_html,
            figures_html,
            authors_empty,
            authors_table,
            sections_empty,
            sections_table,
            xrefs_empty,
            xrefs_table,
            eq_empty,
            equations_table,
            links_empty,
            links_table,
            json_view,
        ]

        def _cleared(card_html: str) -> dict:
            """Hide the last paper's results: they must not sit beside another file."""
            return {
                first_run_notice: _notice_update(),
                result_card: card_html,
                downloads_row: gr.Row(visible=False),
                notes_box: gr.Accordion(visible=False),
                result_tabs: gr.Tabs(visible=False),
                **{
                    button: gr.DownloadButton(value=None, visible=False)
                    for button in download_buttons
                },
            }

        def _table(empty, table, rows) -> dict:
            return {
                empty: gr.Markdown(visible=not rows),
                table: gr.Dataframe(rows, visible=bool(rows)),
            }

        def _results(paper_json: dict, paths: dict) -> dict:
            result = _parse_json_response(paper_json)
            notes = _build_notes_md(paper_json)
            matches = _build_bib_matches_data(result)
            updates = {
                first_run_notice: _notice_update(),
                result_card: _build_paper_card_html(result),
                downloads_row: gr.Row(visible=True),
                notes_box: gr.Accordion(visible=bool(notes), open=True),
                notes_md: notes,
                result_tabs: gr.Tabs(visible=True),
                matches_box: gr.Accordion(
                    label=f"Crossref matches ({len(matches)})", visible=bool(matches)
                ),
                matches_table: matches,
                text_html: _build_text_html(result),
                tables_html: _build_tables_html(result),
                figures_html: _build_figures_html(result, images_enabled=figures_enabled),
                # The tree viewer shows the image-free copy (base64 blobs are
                # unreadable and heavy in a browser); the JSON download keeps them.
                json_view: _strip_figure_images(paper_json),
            }
            updates.update(_table(refs_empty, refs_table, _build_references_data(result)))
            updates.update(_table(authors_empty, authors_table, _build_authors_data(result)))
            updates.update(_table(sections_empty, sections_table, _build_sections_data(result)))
            updates.update(_table(xrefs_empty, xrefs_table, _build_xrefs_data(result)))
            updates.update(_table(eq_empty, equations_table, _build_equations_data(result)))
            updates.update(_table(links_empty, links_table, _build_links_data(result)))
            for kind, button in downloads.items():
                if button is not None:
                    path = paths.get(kind)
                    updates[button] = gr.DownloadButton(value=path, visible=bool(path))
            return updates

        def _settings_changed() -> dict:
            """Refuse a run on a page that shows settings which are not in use."""
            return {
                **_cleared(
                    _error_html(
                        _ShownError(
                            "This page did not show the settings in use",
                            "Your paper was not read. The settings are the same for everyone "
                            "who uses this demo, and they can change while a page is open.",
                            "The page shows them now. To go on with them, click "
                            "<strong>Extract</strong> again.",
                        )
                    )
                ),
                **_settings_now(),
            }

        async def _process_file(
            file_path,
            shown_mode=None,
            shown_details=None,
            shown_version=None,
            progress=gr.Progress(),
        ):
            if file_path is None:
                return _cleared(
                    _error_html(
                        _ShownError(
                            "Choose a paper first",
                            "Drop a file in the box above, or click <strong>Try a sample "
                            "paper</strong>.",
                        )
                    )
                )
            file_name = os.path.basename(file_path)
            pipeline_state["loop"] = asyncio.get_running_loop()
            started = time.perf_counter()
            try:
                _check_file_size(file_path)
                await asyncio.to_thread(_check_page_count, file_path)
                if not warmup_done.is_set():
                    start_background_warmup()
                    progress(0.02, desc="Warming up models (first startup)…")
                    await asyncio.to_thread(warmup_done.wait)
                progress(0.0, desc="Starting…")
                first_run = not pipeline_state["warm"]
                downloading = bool(_current_pending()) if first_run else False
                tracker = _GradioProgress(
                    progress,
                    text_layer_only=pipeline_state["ocr_backend"] == "text-layer",
                    first_run=first_run,
                    downloading=downloading,
                )
                async with pipeline_lock:
                    # With the lock held no switch can come between this and the run.
                    # Both the monotonic version and the rendered details (mode, endpoints,
                    # Crossref enrichment, preset) must match what is in use.
                    stale_version = (
                        shown_version is not None
                        and shown_version != pipeline_state["settings_version"]
                    )
                    stale_details = shown_details is not None and (
                        shown_mode,
                        shown_details,
                    ) != (_current_mode(), _details_now())
                    if stale_version or stale_details:
                        return _settings_changed()
                    try:
                        paper_json = await _process_upload(
                            pipeline_state["pipeline"],
                            file_path,
                            redact=bool(public_notice),
                            progress=tracker,
                        )
                    except Exception as exc:
                        # A file refused before any model loaded leaves them unloaded.
                        if getattr(exc, "failed_stage", None) != "validate":
                            pipeline_state["warm"] = True
                        raise
                    pipeline_state["warm"] = True
                logger.info(
                    "%s: extracted in %.1fs",
                    _log_file_label(file_name, redact=bool(public_notice)),
                    time.perf_counter() - started,
                )
                progress(0.97, desc="Preparing the downloads…")
                stripped_json = _strip_figure_images(paper_json)
                # Serializing an export takes tens of ms (more with figure images):
                # off the loop that serves every other demo user.
                paths = await asyncio.to_thread(
                    _write_downloads, paper_json, stripped_json, figures_enabled
                )
                return _results(paper_json, paths)
            except _ShownError as shown:
                return _cleared(_error_html(shown))
            except Exception as exc:  # noqa: BLE001 — every failure is explained on the page
                from bibr.exceptions import BibrError

                logged_name = _log_file_label(file_name, redact=bool(public_notice))
                if isinstance(exc, BibrError):
                    # The stage that failed has usually logged it already.
                    logger.info("%s: %s", logged_name, exc)
                else:
                    logger.exception("The demo failed on %s", logged_name)
                return _cleared(
                    _error_html(
                        _explain_failure(
                            exc,
                            file_name=file_name,
                            text_layer_only=pipeline_state["ocr_backend"] == "text-layer",
                        )
                    )
                )

        async def _aclose_pipeline() -> None:
            if not warmup_done.is_set():
                await asyncio.to_thread(warmup_done.wait, 30.0)
            await pipeline_state["pipeline"].aclose()

        def _close_pipeline(timeout: float = 120.0) -> None:
            """Close the pipeline on the event loop its runs used.

            Its models and batchers belong to that loop; closing them from a
            new one fails. Before any run, a new loop does.
            """
            loop = pipeline_state.get("loop")
            if loop is not None and loop.is_running():
                asyncio.run_coroutine_threadsafe(_aclose_pipeline(), loop).result(timeout)
            else:
                asyncio.run(_aclose_pipeline())

        # For whoever stops the demo (``bibr demo`` once Gradio returns): the
        # managed OCR/LLM servers run in their own session and would otherwise
        # outlive the process.
        demo.aclose_pipeline = _aclose_pipeline
        demo.close_pipeline = _close_pipeline
        # What ``bibr demo`` prints when it starts.
        demo.status_summary = status_summary
        demo.first_run_notice = initial_notice
        demo.public_notice = public_notice
        demo.zerogpu_enabled = zerogpu_active
        # Seconds the models took to load ahead of time (DEMO_WARMUP), else None.
        demo.warm_up_seconds = warm_up_seconds
        demo.warmup_done = warmup_done

        warmup_start_lock = threading.Lock()
        warmup_started = False

        def start_background_warmup() -> bool:
            """Start the ``DEMO_WARMUP=background`` loader thread once, idempotently.

            Call after ``demo.launch(..., prevent_thread_lock=True)`` when
            ``defer_warmup=True`` so ONNX model loading never starves Gradio's
            startup localhost probe on 2-vCPU containers.
            """
            nonlocal warmup_started
            if not pipeline_state["warming"]:
                return False
            with warmup_start_lock:
                if warmup_started:
                    return False
                warmup_started = True

            def _bg_warmup() -> None:
                try:
                    # Single worker keeps a CPU core free for Gradio HTTP traffic
                    # while warming models on 2-vCPU containers.
                    elapsed = _warm_up_pipeline(
                        pipeline,
                        text_layer_route=(effective_ocr == "text-layer"),
                        max_workers=1,
                    )
                except Exception:  # noqa: BLE001 — first paper loads models instead
                    logger.warning(
                        "The demo could not load its models in the background", exc_info=True
                    )
                else:
                    pipeline_state["warm"] = True
                    demo.warm_up_seconds = elapsed
                    logger.info("Models loaded in the background in %.1fs", elapsed)
                finally:
                    pipeline_state["warming"] = False
                    warmup_done.set()

            threading.Thread(target=_bg_warmup, name="bibr-demo-bg-warmup", daemon=True).start()
            return True

        demo.start_background_warmup = start_background_warmup
        if pipeline_state["warming"] and not defer_warmup:
            start_background_warmup()

        gpu_result_state = gr.State(value=None) if zerogpu_active else None
        selection_outputs = [run_btn, *result_outputs]
        if gpu_result_state is not None:
            selection_outputs.append(gpu_result_state)

        def _new_selection(*, has_file: bool, message: str = "") -> dict:
            updates = _cleared(message)
            updates[run_btn] = gr.Button(interactive=has_file)
            if gpu_result_state is not None:
                updates[gpu_result_state] = None
            return updates

        # A sample also populates the file picker. Only start extraction once
        # that succeeded, so a failed copy cannot run a previous upload.
        def _select_sample() -> dict:
            return {file_input: _copy_sample_paper(), **_new_selection(has_file=True)}

        def _on_sample(cancels=None):
            return sample_btn.click(
                fn=_select_sample,
                outputs=[file_input, *selection_outputs],
                show_progress="hidden",
                api_visibility="private",
                cancels=cancels,
            )

        # The runs that another file stops: their result would come up beside it.
        runs: list = []
        if gpu_result_state is not None:
            sample_loaded = _on_sample()
            gpu_config: _ZeroGPUConfig = {
                "mode": run_mode,
                "ocr_backend": effective_ocr,
                "llm_backend": llm_backend,
                "refs": refs,
                "memory_mode": memory_mode or "balanced",
                "redact": bool(public_notice),
            }
            gpu_config_state = gr.State(value=gpu_config)
            gpu_extract_handler = zerogpu_decorator(_extract_paper_for_zerogpu)

            async def _render_zerogpu_result(file_path, payload):
                if not isinstance(payload, dict) or payload.get("status") == "empty":
                    return _cleared(
                        _error_html(
                            _ShownError(
                                "Choose a paper first",
                                "Drop a file in the box above, or click <strong>Try a sample "
                                "paper</strong>.",
                            )
                        )
                    )
                # The worker cannot be stopped, so another file may be chosen by now.
                if payload.get("file_path", file_path) != file_path:
                    return gr.skip()
                status = payload.get("status")
                if status == "shown_error":
                    return _cleared(
                        _error_html(
                            _ShownError(
                                str(payload.get("heading") or "Cannot read this file"),
                                *(str(p) for p in payload.get("paragraphs") or ()),
                            )
                        )
                    )
                file_name = os.path.basename(file_path) if file_path else "uploaded file"
                if status == "ok":
                    paper_json = payload["paper_json"]
                    pipeline_state["warm"] = True
                    stripped_json = _strip_figure_images(paper_json)
                    paths = await asyncio.to_thread(
                        _write_downloads, paper_json, stripped_json, figures_enabled
                    )
                    return _results(paper_json, paths)

                exc = _reconstruct_zerogpu_error(payload)
                logged_name = _log_file_label(file_name, redact=bool(public_notice))
                if payload.get("is_bibr_error"):
                    logger.info("%s: %s", logged_name, exc)
                else:
                    logger.error(
                        "The demo failed on %s\n%s",
                        logged_name,
                        payload.get("traceback") or exc,
                    )
                return _cleared(
                    _error_html(
                        _explain_failure(
                            exc,
                            file_name=file_name,
                            text_layer_only=pipeline_state["ocr_backend"] == "text-layer",
                        )
                    )
                )

            # A failed GPU allocation has no new output. Never render a prior
            # paper from session state on quota errors or worker timeouts.
            for trigger in (run_btn.click, sample_loaded.success):
                trigger(
                    fn=gpu_extract_handler,
                    inputs=[file_input, gpu_config_state],
                    outputs=[gpu_result_state],
                    show_progress_on=[result_card],
                    api_visibility="private",
                ).success(
                    fn=_render_zerogpu_result,
                    inputs=[file_input, gpu_result_state],
                    outputs=result_outputs,
                    show_progress="hidden",
                    api_visibility="private",
                )
        else:

            def _on_run(trigger):
                return trigger(
                    fn=_process_file,
                    inputs=[file_input, mode_toggle, status_display, settings_version_state],
                    outputs=[*settings_shown, *result_outputs],
                    show_progress_on=[result_card],
                    api_visibility="private",
                )

            runs.append(_on_run(run_btn.click))
            # The sample stops a run of Extract only, never the run it starts itself.
            sample_loaded = _on_sample(cancels=list(runs))
            runs.append(_on_run(sample_loaded.success))
        # A new or removed file hides the last paper's results and stops the run in work.
        file_input.upload(
            fn=lambda: _new_selection(has_file=True, message=_READY_HTML),
            outputs=selection_outputs,
            show_progress="hidden",
            api_visibility="private",
            cancels=runs or None,
        )
        file_input.clear(
            fn=lambda: _new_selection(has_file=False),
            outputs=selection_outputs,
            show_progress="hidden",
            api_visibility="private",
            cancels=runs or None,
        )

    if queue_max_size is not None:
        demo.queue(default_concurrency_limit=1, max_size=queue_max_size)

    return demo

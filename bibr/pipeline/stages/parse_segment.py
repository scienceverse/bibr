"""ParseSegmentStage — PDFParser + wtpsplit sentence segmentation."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from bibr.exceptions import ModelOverrideError
from bibr.extract.printed_licence import read_printed_licence
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.structure.annotation_links import add_furniture_links
from bibr.structure.table_links import add_table_links, repair_links_from_targets
from bibr.utils.current_paper import note_paper
from bibr.utils.link_targets import LinkTargets

if TYPE_CHECKING:
    from bibr.pipeline.context import PipelineContext

logger = logging.getLogger(__name__)


def _parse_pdf(ocr_regions, outline=None, *, settings=None, first_page_index=0, link_targets=None):
    """Build PDFParser and run parse() — sync, CPU-heavy.

    ``outline`` (PDF bookmarks) is threaded through only when present, so the
    default (outline-off) construction stays ``PDFParser(ocr_regions)``.
    ``first_page_index`` tells the parser which absolute page the slice starts
    at, so front-matter heuristics keep firing under ``--pages``/``start_page``.
    ``link_targets`` (the targets of the PDF's link annotations) is passed only
    when the PDF has any.
    """
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        ocr_regions,
        outline=outline,
        settings=settings,
        first_page_index=first_page_index,
        **({"link_targets": link_targets} if link_targets else {}),
    )
    contents = parser.parse()
    return parser, contents


async def _gather_cancelling(*jobs: Callable[[], Awaitable[Any]] | None) -> list[Any]:
    """``asyncio.gather``, except that a failure cancels the rest and waits for them.

    A bare gather raises the first error and leaves the others running with no
    owner: a paper whose parse failed would still queue its document-layer
    rebuild, under the process-wide pdfium lock, and its model passes. A thread
    that is already running cannot be stopped; this stops a call still queued
    for the pool and the later steps of a coroutine.
    """

    # The parse may fail and cancel this group before its first event-loop
    # turn. Only create a coroutine once there is a task to await it.
    async def run(job: Callable[[], Awaitable[Any]] | None) -> Any:
        return await job() if job is not None else None

    tasks = [asyncio.create_task(run(job)) for job in jobs]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _document_layer(fs, settings, *, start_page, end_page):
    """The file's document layer with its regions as blocks; never raise."""
    try:
        from bibr.document.rebuild import ensure_document_layer

        return await asyncio.to_thread(
            ensure_document_layer, fs, settings, start_page=start_page, end_page=end_page
        )
    except Exception:  # noqa: BLE001 - the internal layer must never fail parsing
        logger.warning("Document layer failed; continuing without it", exc_info=True)
        return None


def paper_key(fs) -> str:
    """The name a paper's model override failures are counted under."""
    return str(getattr(fs, "file_hash", None) or getattr(fs, "paper_id", None) or fs.path)


def _note_override_failure(settings, env: str, exc: BaseException, warnings, paper) -> None:
    """Record an overridden model's error on the paper; several in a row stop the run."""
    if settings is None:
        return
    from bibr.utils.model_overrides import note_inference_failure

    warning = note_inference_failure(settings, env, exc, paper=paper)
    if warning is not None and warnings is not None:
        warnings.append(warning)


def _note_override_ran(settings, env: str, paper) -> None:
    if settings is not None:
        from bibr.utils.model_overrides import note_inference_success

        note_inference_success(settings, env, paper=paper)


async def _predict_front_roles(
    rm,
    ocr_regions,
    *,
    first_page_index: int,
    settings=None,
    warnings=None,
    paper=None,
    front_regions=None,
):
    """Run the optional front-role classifier off the event loop.

    Never raises, except for an overridden classifier that cannot be loaded, or
    that raised on several papers in a row. An overridden classifier's error on
    this paper adds a warning to ``warnings`` (``settings`` are the run's).
    Loading it is off the loop too: the first paper reads the bundle (a
    download, on a first run).
    """
    from bibr.extract.front_role import FrontRolePredictions

    ensure = getattr(rm, "ensure_front_role", None)
    if ensure is None:
        return None
    try:
        classifier = await asyncio.to_thread(ensure)
        if classifier is None:
            return None
        kwargs: dict[str, object] = {
            "first_page_index": first_page_index,
            "scope_for_pipeline": True,
        }
        if front_regions is not None:
            kwargs["regions"] = front_regions
        try:
            predictions = await asyncio.to_thread(classifier.predict_pages, ocr_regions, **kwargs)
        except TypeError:
            predictions = await asyncio.to_thread(
                classifier.predict_pages, ocr_regions, first_page_index=first_page_index
            )
    except ModelOverrideError:
        raise  # an overridden model that cannot load (bibr.utils.model_overrides)
    except Exception as exc:  # noqa: BLE001 - an optional prior must never fail parsing
        logger.warning("Front-role classification failed; continuing without it", exc_info=True)
        _note_override_failure(settings, "ML_FRONT_ROLE_MODEL_ID", exc, warnings, paper)
        return None
    _note_override_ran(settings, "ML_FRONT_ROLE_MODEL_ID", paper)
    return predictions if isinstance(predictions, FrontRolePredictions) else None


async def _tag_front_matter(
    rm,
    ocr_regions,
    *,
    first_page_index: int,
    settings=None,
    warnings=None,
    paper=None,
    front_regions=None,
):
    """Run the optional front-matter tagger off the event loop.

    Never raises, except for an overridden tagger that cannot be loaded, or that
    raised on several papers in a row; an overridden tagger's error on this
    paper adds a warning to ``warnings``. ``front_regions`` are the regions
    built from ``ocr_regions``, or what reads a Word file's (its parser's
    ``front_regions``), called off the loop as well.

    ``settings`` are the run's: a standard run turns the tagger on for itself, so
    the resource manager's own settings would leave it off. Loading the tagger
    is off the loop too: the first paper reads the bundle (a download, on a
    first run) and opens the session.
    """
    ensure = getattr(rm, "ensure_front_tagger", None)
    if ensure is None:
        return None
    try:
        tagger = await asyncio.to_thread(ensure, settings)
        if tagger is None:
            return None
        # The run decides (bibr.run_mode.run_settings): the local rules go with the tagger.
        rules = bool(getattr(settings, "FRONT_TAGGER_RULES", False))
        min_confidence = getattr(getattr(settings, "ml", None), "front_tagger_min_confidence", None)
        from bibr.extract.front_role import build_front_regions
        from bibr.front_tagger.contract import MAX_PAGES
        from bibr.front_tagger.runtime import tag_front_matter
        from bibr.input.docx_front import checked_front_matter

        def run():
            word_file = callable(front_regions)
            if front_regions is None:
                regions = build_front_regions(ocr_regions, first_page_index=first_page_index)
            else:
                regions = front_regions() if word_file else front_regions
            answer = tag_front_matter(
                tagger,
                regions,
                first_page_index=first_page_index,
                rules=rules,
                min_confidence=min_confidence,
            )
            if not word_file:
                return answer
            return replace(
                checked_front_matter(answer, regions, min_confidence),
                opening_text="\n".join(row.text for row in regions if row.page < MAX_PAGES),
            )

        tagged = await asyncio.to_thread(run)
    except ModelOverrideError:
        raise  # an overridden model that cannot load (bibr.utils.model_overrides)
    except Exception as exc:  # noqa: BLE001 - an optional reading must never fail parsing
        logger.warning("Front-matter tagging failed; continuing without it", exc_info=True)
        _note_override_failure(settings, "ML_FRONT_TAGGER_MODEL_ID", exc, warnings, paper)
        return None
    _note_override_ran(settings, "ML_FRONT_TAGGER_MODEL_ID", paper)
    return tagged


def _front_page_was_read(fs, first_page_index: int) -> bool:
    """Whether OCR read the paper's first page (a scan or a broken text layer).

    The front-matter tagger learned from born-digital pages and misses most
    abstracts on scans, so a run that has an LLM leaves those to it; a standard run
    tags them anyway and notes it. A page with no class (no inspection) counts
    as born-digital, as everywhere else.
    """
    try:
        from bibr.scan.page_kind import PageKind, ensure_page_kinds

        kind = ensure_page_kinds(fs).get(first_page_index)
    except Exception:  # noqa: BLE001 - a missing class is not a scan
        return False
    return kind in (PageKind.SCAN, PageKind.BROKEN_TEXT_LAYER)


def _split_scanned_articles(fs) -> None:
    """Drop neighbouring articles' regions from the file's scanned pages; never raise."""
    try:
        from bibr.scan.articles import describe, split_articles
        from bibr.scan.page_kind import ensure_page_kinds

        split = split_articles(fs.ocr_regions, ensure_page_kinds(fs))
    except Exception:  # noqa: BLE001 - the split is an addition, never a dependency
        logger.warning(
            "Article split failed for %s; parsing every region", fs.path.name, exc_info=True
        )
        return
    if not split.changed:
        return
    fs.ocr_regions = split.pages
    message = describe(split)
    logger.info("%s: %s", fs.path.name, message)
    fs.warnings.append(ProcessingWarning(WarningCode.SCAN_ARTICLE_SPLIT, message))


def _drop_neighbouring_articles(fs) -> None:
    """Drop what a born-digital PDF prints of the articles before and after its own; never raise."""
    try:
        from bibr.scan.articles import describe, split_digital_pages
        from bibr.scan.page_kind import PageKind, ensure_page_kinds

        scanned = {page for page, kind in ensure_page_kinds(fs).items() if kind == PageKind.SCAN}
        split = split_digital_pages(fs.ocr_regions, scanned)
    except Exception:  # noqa: BLE001 - the split is an addition, never a dependency
        logger.warning(
            "Could not look for neighbouring articles in %s; parsing every region",
            fs.path.name,
            exc_info=True,
        )
        return
    if not split.changed:
        return
    fs.ocr_regions = split.pages
    message = describe(split, "")
    logger.info("%s: %s", fs.path.name, message)
    fs.warnings.append(ProcessingWarning(WarningCode.NEIGHBOUR_ARTICLES_DROPPED, message))


async def _fuse_companion_pdf(fs, contents, ctx: PipelineContext) -> None:
    """Enrich a parsed JATS paper with its paired companion PDF off the event loop."""
    from bibr.fusion.fuse import fuse_jats_with_pdf

    pdf_data = fs.companion_pdf_bytes
    if pdf_data is None and fs.companion_pdf_path is not None:
        pdf_path = fs.companion_pdf_path
        try:
            pdf_data = await asyncio.to_thread(pdf_path.read_bytes)
        except OSError as exc:
            logger.warning(
                "Could not read companion PDF %s for %s: %s",
                pdf_path,
                fs.path.name,
                exc,
            )
            fs.warnings.append(
                ProcessingWarning(
                    WarningCode.JATS_PDF_FUSION_FAILED,
                    f"Could not read companion PDF {pdf_path.name} ({exc}); "
                    "kept JATS extraction without PDF grounding.",
                )
            )
            return

    if not pdf_data:
        return

    include_figures = (
        ctx.config.include_figures
        if ctx.config.include_figures is not None
        else ctx.settings.FIGURE_IMAGES
    )
    report = await asyncio.to_thread(
        fuse_jats_with_pdf,
        contents,
        pdf_data,
        include_figures=bool(include_figures),
    )
    if report.warnings:
        fs.warnings.extend(report.warnings)
    fs.companion_pdf_bytes = None
    logger.debug(
        "%s: JATS+PDF fusion %s (%d pages, %d/%d body sents grounded, %d figs/%d cropped, "
        "%d tables/%d recovered)",
        fs.path.name,
        "ok" if report.succeeded else ("mismatch" if report.aborted_mismatch else "failed"),
        report.page_count,
        report.alignment.matched_body_sentences,
        report.alignment.total_body_sentences,
        report.floats.figures_grounded,
        report.floats.figures_cropped,
        report.floats.tables_grounded,
        report.floats.tables_recovered,
    )


class ParseSegmentStage:
    name = "parse"
    # FileState fields consumed / populated (see validate_stage_contracts).
    requires = ("ocr_regions",)
    produces = ("contents",)

    async def run(self, ctx: PipelineContext) -> None:
        ctx.progress.stage_start(self.name)
        t0 = time.monotonic()
        rm = ctx.resources
        try:
            rm.ensure_segmenter()
        except Exception as exc:  # noqa: BLE001 - every file needs it; record per file
            for fs in ctx.alive():
                fs.set_error(
                    f"Sentence segmenter failed to load: {exc}",
                    code="parse_failed",
                    stage=self.name,
                    exc=exc,
                )
            logger.warning("Sentence segmenter failed to load", exc_info=True)
            ctx.progress.stage_end(self.name)
            return

        async def _process_one(fs):
            note_paper(fs.path.name)
            try:
                fs_t0 = time.monotonic()
                native_parser = getattr(fs, "_native_parser", None)
                native_info = getattr(fs, "native_metadata", None)
                if not isinstance(native_info, dict) or not getattr(
                    ctx.settings, "FRONT_TAGGER_RULES", False
                ):
                    native_info = {}
                first_page = ctx.config.start_page or 0
                doc_layer_job = None
                roles_job = None
                tagger_job = None
                role_warnings: list[ProcessingWarning] = []
                tagger_warnings: list[ProcessingWarning] = []
                scanned = False
                side_task = None

                if native_parser is not None:
                    parser = native_parser
                    contents = fs.contents
                    # A standard run reads the title page of a Word file as it
                    # reads a PDF's first pages; an LLM run reads its text.
                    title_page = getattr(native_parser, "front_regions", None)
                    if title_page is not None and ctx.settings.ml.front_tagger_mode == "only":
                        tagger_job = partial(
                            _tag_front_matter,
                            rm,
                            (),
                            first_page_index=0,
                            settings=ctx.settings,
                            warnings=tagger_warnings,
                            paper=paper_key(fs),
                            front_regions=title_page,
                        )
                        side_task = asyncio.create_task(_gather_cancelling(None, None, tagger_job))
                else:
                    if ctx.settings.pipeline.scan_article_split is True and fs.ocr_regions:
                        _split_scanned_articles(fs)
                    if fs.ocr_regions:
                        _drop_neighbouring_articles(fs)
                    # Offload sync CPU-heavy parse to a thread so concurrent
                    # files can interleave on the event loop and the thread
                    # pool can fan out across cores. The PDF outline (when
                    # harvested) rides along as an authoritative heading-level
                    # signal; when absent the call stays single-arg so the
                    # default path is unchanged.
                    outline = getattr(fs, "pdf_outline", None)
                    parse_args = (fs.ocr_regions,) if outline is None else (fs.ocr_regions, outline)
                    # The PDF's link targets ride along only when it has any.
                    links = LinkTargets.from_uri_dicts(getattr(fs, "pdf_uri_links", None))
                    # Document layer, front-role classifier, and front-matter
                    # tagger depend only on fs.ocr_regions (not on _parse_pdf),
                    # so run them concurrently with _parse_pdf and share the
                    # built FrontRegion list between role and tagger models.
                    if ctx.settings.pipeline.document_layer is True:
                        doc_layer_job = partial(
                            _document_layer,
                            fs,
                            ctx.settings,
                            start_page=ctx.config.start_page,
                            end_page=ctx.config.end_page,
                        )

                    if fs.ocr_regions:
                        from bibr.extract.front_role import build_front_regions

                        front_regions = build_front_regions(
                            fs.ocr_regions, first_page_index=first_page
                        )
                        pkey = paper_key(fs)
                        roles_job = partial(
                            _predict_front_roles,
                            rm,
                            fs.ocr_regions,
                            first_page_index=first_page,
                            settings=ctx.settings,
                            warnings=role_warnings,
                            paper=pkey,
                            front_regions=front_regions,
                        )
                        scanned = _front_page_was_read(fs, first_page)
                        # An LLM that is asked in every doubt reads a scan on its own. bibr's
                        # own models read its title and abstract worse than the tagger, and
                        # with the tagger alone there is no LLM to leave a scan to.
                        reads_scans = ctx.settings.ml.front_tagger_mode in ("first", "only")
                        if scanned and not reads_scans:
                            logger.debug(
                                "%s: front page went through OCR; the front-matter tagger skips it",
                                fs.path.name,
                            )
                        else:
                            # The role classifier and the source text keep the
                            # original page. Restore verified spaces, and the
                            # line drawn between two names, only in the
                            # tagger's byline so its tokens can carry names.
                            byline_regions = front_regions
                            repairs = native_info.get("_author_spaces") or []
                            gap_rows = native_info.get("_gap_rows") or []
                            if repairs or gap_rows:
                                from bibr.input.name_gaps import set_names_apart
                                from bibr.input.pdf_metadata import restore_author_spaces

                                byline_regions = [
                                    replace(
                                        region,
                                        text=set_names_apart(
                                            restore_author_spaces(region.text, repairs), gap_rows
                                        ),
                                    )
                                    if region.page == first_page
                                    else region
                                    for region in front_regions
                                ]
                            tagger_job = partial(
                                _tag_front_matter,
                                rm,
                                fs.ocr_regions,
                                first_page_index=first_page,
                                settings=ctx.settings,
                                warnings=tagger_warnings,
                                paper=pkey,
                                front_regions=byline_regions,
                            )

                    # Launch the independent side tasks (document layer,
                    # front-role GBM, front-matter tagger) alongside PDF
                    # parsing, and overlap them behind sentence segmentation
                    # instead of blocking segment_batch on the tagger.
                    side_task = asyncio.create_task(
                        _gather_cancelling(doc_layer_job, roles_job, tagger_job)
                    )
                    try:
                        parser, contents = await asyncio.to_thread(
                            _parse_pdf,
                            *parse_args,
                            settings=ctx.settings,
                            first_page_index=first_page,
                            **({"link_targets": links} if links else {}),
                        )
                        fs.contents = contents
                    except BaseException:
                        side_task.cancel()
                        with contextlib.suppress(BaseException):
                            await side_task
                        raise

                try:
                    # Hand captured reference-line geometry to the extract stage.
                    if contents is not None:
                        contents.ref_line_geometry = getattr(fs, "ref_line_geometry", None)
                        contents.ref_page_lines = getattr(fs, "ref_page_lines", None)
                        contents.pdf_uri_links = getattr(fs, "pdf_uri_links", None)
                        if creators := native_info.get("_pdf_creators"):
                            contents.pdf_creator_names = tuple(creators)
                        if native_parser is None and fs.ocr_regions:
                            contents.printed_licence = read_printed_licence(
                                fs.ocr_regions, contents.pdf_uri_links, first_page=first_page + 1
                            )

                    assembler = parser.assembler
                    if len(assembler):
                        texts = assembler.segmentable_texts
                        if texts:
                            # segment_batch serializes access to the shared,
                            # non-thread-safe segmenter internally.
                            all_segments = await rm.segmenter.segment_batch(texts)
                        else:
                            all_segments = []
                        await asyncio.to_thread(parser.apply_segmentation, contents, all_segments)
                    await asyncio.to_thread(parser.create_content_sections, contents)

                    # JATS + PDF multimodal fusion: ground JATS sentences/floats
                    # onto companion PDF pages & bboxes, crop figures, recover
                    # image-only JATS tables, and audit XML-vs-PDF discrepancies.
                    if (
                        contents is not None
                        and native_parser is not None
                        and getattr(contents, "native_xml_authoritative", False)
                        and (
                            fs.companion_pdf_path is not None or fs.companion_pdf_bytes is not None
                        )
                    ):
                        await _fuse_companion_pdf(fs, contents, ctx)

                    if side_task is not None:
                        doc_layer, predictions, tagged = await side_task
                        if role_warnings:
                            fs.warnings.extend(role_warnings)
                        if tagger_warnings:
                            fs.warnings.extend(tagger_warnings)
                        if contents is not None:
                            if doc_layer_job is not None:
                                contents.document = doc_layer
                            if predictions is not None:
                                contents.front_role_predictions = predictions
                            if tagger_job is not None:
                                contents.front_tagger_asked = True
                                if tagged is not None and scanned:
                                    tagged = replace(
                                        tagged, problems=[*tagged.problems, "scanned_front_page"]
                                    )
                                contents.front_tagger_result = tagged
                except BaseException:
                    if side_task is not None and not side_task.done():
                        side_task.cancel()
                        with contextlib.suppress(BaseException):
                            await side_task
                    raise

                if contents is not None:
                    # Links printed in table cells, which are in no sentence.
                    # HTML, DOCX and JATS input reads only a URL printed in
                    # full as a link from text, here as in its sentences.
                    # Both run after segmentation: sentence links exist only
                    # from there on.
                    add_table_links(contents, bare=native_parser is None)
                    add_furniture_links(contents)
                    repair_links_from_targets(contents)

                fs.stage_times["parse_segment"] = time.monotonic() - fs_t0
            except Exception as e:  # noqa: BLE001
                fs.set_error(
                    f"Parse/segment failed: {e}",
                    code="parse_failed",
                    stage=self.name,
                    exc=e,
                )
                logger.warning("Parse failed for %s", fs.path.name, exc_info=True)

        try:
            await asyncio.gather(*(_process_one(fs) for fs in ctx.alive()))
        finally:
            if ctx.config.memory_mode == "aggressive":
                rm.unload_segmenter()

        logger.debug("Parse+segment stage: %.1fs", time.monotonic() - t0)
        ctx.progress.stage_end(self.name)

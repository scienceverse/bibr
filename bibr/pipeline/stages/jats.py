"""JatsHandlingStage — native JATS/BITS XML (and PMC bundle) parse via lxml."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

from bibr.input.jats_bundle import ValidatedJatsDocument
from bibr.input.supported_files import is_jats_extension, is_jats_xml_extension

if TYPE_CHECKING:
    from bibr.pipeline.context import PipelineContext
    from bibr.pipeline.state import FileState

logger = logging.getLogger(__name__)

_allow_sibling_images = ContextVar("allow_jats_sibling_images", default=True)


@contextmanager
def without_sibling_images() -> Iterator[None]:
    """Limit a tool request to the one file it was explicitly given."""
    token = _allow_sibling_images.set(False)
    try:
        yield
    finally:
        _allow_sibling_images.reset(token)


def _local_asset_dir_for(fs: FileState) -> Path | None:
    """Return the XML's local directory for sibling raster images, or ``None``.

    Never reads disk for server/MCP/stdin uploads (``caller_bytes`` supplied or
    an ephemeral ``bibr-stdin-*`` temp directory) or for archive bundles.
    """
    if not _allow_sibling_images.get() or fs.caller_bytes is not None:
        return None
    if not is_jats_xml_extension(fs.path):
        return None
    try:
        parent = fs.path.parent
        if parent.name.startswith(("bibr-stdin-", "bibr-mcp-url-", "bibr-serve-upload-")):
            return None
        if fs.path.is_file() and parent.is_dir():
            return parent
    except OSError:
        return None
    return None


class JatsHandlingStage:
    name = "jats"
    # FileState fields consumed / populated (see validate_stage_contracts).
    requires = ("pdf_bytes",)
    produces = ("contents", "_native_parser")

    async def run(self, ctx: PipelineContext) -> None:
        alive = ctx.alive()
        xml_files = [
            fs
            for fs in alive
            if isinstance(fs.native_validation_artifact, ValidatedJatsDocument)
            or is_jats_extension(fs.path)
        ]
        if not xml_files:
            return

        ctx.progress.stage_start(self.name)
        from bibr.input.jats_native import JatsParser

        async def _process_one(fs: FileState) -> None:
            fs_t0 = time.monotonic()
            try:
                if fs.pdf_bytes is None:
                    raise RuntimeError("XML bytes missing — validate stage did not load file")
                content = fs.pdf_bytes
                artifact = fs.native_validation_artifact
                include_figures = ctx.config.include_figures
                if include_figures is None:
                    include_figures = ctx.settings.FIGURE_IMAGES
                local_asset_dir = _local_asset_dir_for(fs) if include_figures else None

                def _parse():
                    if isinstance(artifact, ValidatedJatsDocument):
                        parser = JatsParser(
                            artifact.xml_bytes or content,
                            parsed_root=artifact,
                            assets=None if include_figures else {},
                            local_asset_dir=local_asset_dir,
                        )
                    elif artifact is not None or local_asset_dir is not None:
                        parser = JatsParser(
                            content, parsed_root=artifact, local_asset_dir=local_asset_dir
                        )
                    else:
                        parser = JatsParser(content)
                    return parser, parser.parse()

                parser, fs.contents = await asyncio.to_thread(_parse)
                # Adopt an embedded companion PDF from a PMC archive bundle only
                # when the caller did not supply an explicit companion PDF.
                if (
                    isinstance(artifact, ValidatedJatsDocument)
                    and artifact.companion_pdf_bytes is not None
                    and fs.companion_pdf_path is None
                    and fs.companion_pdf_bytes is None
                ):
                    fs.companion_pdf_bytes = artifact.companion_pdf_bytes
                fs.native_validation_artifact = None
                fs._native_parser = parser
                fs.stage_times[self.name] = time.monotonic() - fs_t0
            except Exception as e:  # noqa: BLE001
                fs.set_error(
                    f"Native JATS parse failed: {e}",
                    code="parse_failed",
                    stage=self.name,
                    exc=e,
                )
                fs.free_all()
                logger.warning("Native JATS parse failed for %s", fs.path.name, exc_info=True)

        if len(xml_files) == 1:
            await _process_one(xml_files[0])
        else:
            await asyncio.gather(*(_process_one(fs) for fs in xml_files))
        ctx.progress.stage_end(self.name)

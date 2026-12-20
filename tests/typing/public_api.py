from pathlib import Path
from typing import assert_type

from bibr.api import BatchResults, Chewer, ChewFailure, Result, chew_file, chew_many
from bibr.config import GlobalSettings, snapshot_settings
from bibr.export import PaperExport
from bibr.export.models import CoreExtractionExport, ProducerExport, RegionExport

settings = snapshot_settings()
assert_type(settings, GlobalSettings)

single = chew_file(Path("paper.pdf"), refs="off", settings=settings)
assert_type(single, Result)
assert_type(single.model, PaperExport)

batch = chew_many([Path("a.pdf"), Path("b.pdf")], refs="off", settings=settings)
assert_type(batch, BatchResults)
assert_type(batch.by_input, tuple[tuple[Path, Result | ChewFailure], ...])
papers: list[Result | ChewFailure] = batch

chewer = Chewer(settings=settings, refs="off")
assert_type(chewer, Chewer)

# Core exports allow extensions. Strict region exports check both fields and
# values. With warn_unused_ignores, weakening either check fails this fixture.
CoreExtractionExport(
    producer=ProducerExport(name="bibr", version="1.0"),
    completed_at="2026-01-01T00:00:00Z",
    vendor_diagnostics={"example": 1},
)
region = RegionExport(page=1, index=2, label="text", bbox=None)
assert_type(region.font_weight, float | None)
RegionExport(page=1, index=2, label="text", bbox=None, typo=4)  # type: ignore[call-arg]
RegionExport(
    page=1,
    index=2,
    label="text",
    bbox=None,
    font_weight="bold",  # type: ignore[arg-type]
)

from pathlib import Path
from typing import assert_type

from bibr.api import BatchResults, Chewer, ChewFailure, Result, chew_file, chew_many
from bibr.config import GlobalSettings, snapshot_settings
from bibr.export import PaperExport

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

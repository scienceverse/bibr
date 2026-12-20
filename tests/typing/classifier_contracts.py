"""Static checks for classifier input, prediction and runtime pairing."""

from pathlib import Path
from typing import assert_type

from bibr.config import GlobalSettings
from bibr.pipeline.classifier_resources import ClassifierResources
from bibr.structure.paper_classifier_common import (
    PaperClassificationInput,
    PaperClassificationPrediction,
)
from bibr.structure.section_classifier import HeaderContext
from bibr.structure.section_classifier_common import SectionPrediction
from bibr.utils.ml_runtime import resolve_runtime


async def classifier_contracts(resources: ClassifierResources, settings: GlobalSettings) -> None:
    header = HeaderContext("Methods", "We interviewed participants.")
    paper = PaperClassificationInput(title="Field study")
    assert_type(await resources.classify_sections([header]), list[SectionPrediction] | None)
    assert_type(await resources.classify_paper(paper), PaperClassificationPrediction | None)
    await resources.classify_paper(header)  # type: ignore[arg-type]
    await resources.classify_section(paper)  # type: ignore[arg-type]

    runtime = resolve_runtime("classifier", settings=settings, bundle=lambda: None, bundle_hint="")
    if runtime[0] == "onnx":
        assert_type(runtime[1], Path)
    else:
        assert_type(runtime[1], None)

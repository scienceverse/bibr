"""Run the parser and the later stages on layout regions written in a test.

The regions have the form the layout model gives them: a label, the text, and a
box on a page of 1000 by 1000 units. No model is loaded and nothing is fetched.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from bibr.clients.skipped import SkippedLlmClient
from bibr.config import GlobalSettings, snapshot_settings
from bibr.schemas import CoreMetadataLLM
from bibr.structure.pdf_parser import PDFParser
from bibr.structure.section_classifier import SectionClassificationResult

_MODEL_SETTINGS = (
    "section_classifier_model_id",
    "paper_classifier_model_id",
    "front_tagger_model_id",
    "front_role_model_id",
    "statement_tagger_model_id",
)


def region(label: str, content: str, box: tuple[int, int, int, int], **extra: Any) -> dict:
    """One layout region; *box* is left, top, right, bottom."""
    return {"label": label, "content": content, "bbox_2d": list(box), **extra}


def parse_pages(pages: list[list[dict]]):
    """The parsed paper; each text that goes to the sentence splitter stays one row."""
    parser = PDFParser(
        [[{"index": index, **row} for index, row in enumerate(page)] for page in pages]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])
    parser.create_content_sections(contents)
    return contents


def settings_without_models() -> GlobalSettings:
    settings = snapshot_settings().model_copy(deep=True)
    for name in _MODEL_SETTINGS:
        setattr(settings.ml, name, None)
    return settings


async def post_parse_pages(pages: list[list[dict]], *, llm_client: Any = None):
    """The paper after post-parse; without *llm_client* no language model is asked."""
    from bibr.pipeline.stages.post_parse import post_parse

    return await post_parse(
        parse_pages(pages),
        file_name="paper.pdf",
        file_hash="paper-hash",
        no_llm=llm_client is None,
        extract_equations=False,
        llm_client=llm_client,
        ref_parse_strategy="off",
        settings=settings_without_models(),
    )


class ReadingLlmClient:
    """A language model that answers only from the text it is given.

    *metadata* gets the general text and the text for the author question.
    *section_types* are its answers for headings; other headings are unknown.
    Every other question fails, as when the service does not answer.
    """

    def __init__(
        self,
        metadata: Callable[[str, str], CoreMetadataLLM] | None = None,
        section_types: Mapping[str, str] | None = None,
    ) -> None:
        self._metadata = metadata
        self._section_types = dict(section_types or {})
        self._no_answer = SkippedLlmClient()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._no_answer, name)

    async def extract_core_metadata(self, text: str, **kwargs: Any) -> CoreMetadataLLM:
        if self._metadata is None:
            return CoreMetadataLLM(authors=[])
        return self._metadata(text, kwargs.get("authors_text") or text)

    async def invoke_structured(
        self, response_model: Any, messages: list[dict], *_args: Any, **_kwargs: Any
    ) -> Any:
        if response_model is not SectionClassificationResult:
            return await self._no_answer.invoke_structured(response_model, messages)
        asked = str(messages).casefold()
        return SectionClassificationResult(
            classifications=[
                {"header": header, "section_type": section_type}
                for header, section_type in self._section_types.items()
                if header.casefold() in asked
            ]
        )

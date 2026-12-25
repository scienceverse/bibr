"""Static checks for shared settings, CLI options and OCR registrations."""

from typing import ClassVar, assert_type

from bibr.config import LlmOptions, Settings
from bibr.local.cli.run_config import ResolvedRunConfig
from bibr.local.ocr import HttpOcrClient
from bibr.ocr.backend import OcrBackend
from bibr.ocr.registry import create, register
from bibr.pipeline.context import MemoryMode, RefParseStrategy

assert_type(Settings.llm, LlmOptions)
assert_type(Settings.pipeline.memory_mode, MemoryMode | None)

config = ResolvedRunConfig(
    ocr_backend="text-layer", memory_mode="balanced", llm_backend="cloud", refs="off"
)
assert_type(config.refs, RefParseStrategy | None)
config.memory_mode = "automatic"  # type: ignore[assignment]


class IncompleteBackend:
    name: ClassVar[str] = "incomplete"


# A constructor that returns must implement the backend protocol.
register(IncompleteBackend)  # type: ignore[type-var]
assert_type(register(HttpOcrClient), type[HttpOcrClient])
assert_type(create("glm-http"), OcrBackend)

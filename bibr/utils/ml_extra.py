"""Clear ImportError for dependencies provided by the optional 'torch' extra.

The extra was called ``ml`` before 0.6; ``ml`` remains an alias of ``torch``
in ``pyproject.toml`` so old install commands keep working. Messages name the
canonical extra.
"""

from bibr.utils.extras import uv_tool_hint

TORCH_EXTRA = "torch"


def torch_extra_hint() -> str:
    """How to add the 'torch' extra to this installation."""
    return uv_tool_hint(TORCH_EXTRA) or "pip install 'bibr[torch]' (or uv sync --extra torch)"


def ml_import_error(feature: str) -> ImportError:
    """Build the ImportError to raise when a 'torch'-extra dependency is missing."""
    return ImportError(f"{feature} requires the '{TORCH_EXTRA}' extra: {torch_extra_hint()}")


def onnxruntime_import_error(feature: str) -> ImportError:
    """Build the ImportError to raise when onnxruntime (a core dependency) is missing."""
    return ImportError(
        f"{feature} requires onnxruntime, which ships with the core install: "
        "pip install onnxruntime (or reinstall bibr)"
    )

"""Versioned loader and status registry for optional ``bibr-native`` extensions.

Each Cython extension in ``native/`` exports an integer ``API_VERSION``.
Call sites load their extension through :func:`load` so:

* ``BIBR_NATIVE=0`` cleanly disables all native extensions (kill switch / A/B arm);
* a missing package records ``"absent"`` without noise;
* a broken shared library (ABI/symbol/architecture mismatch) or stale
  ``API_VERSION`` logs a warning and falls back cleanly instead of raising
  mid-paper; and
* ``bibr doctor`` and ``bibr serve`` can report the exact binding state.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_FALSEY = frozenset({"0", "false", "no", "off"})

#: ``(extension_module_name, bibr_consumer_module, expected_api_version)``.
MODULES: tuple[tuple[str, str, int], ...] = (
    ("_bibr_pdfium", "bibr.ocr._pdfium_bulk", 1),
    ("_bibr_crf", "bibr.ner.crf_numpy", 1),
    ("_bibr_resize", "bibr.layout_onnx", 1),
    ("_bibr_gbm", "bibr.utils.gbm_bundle", 1),
    ("_bibr_tokenizer", "bibr.utils.compact_tokenizer", 1),
)

#: Load status recorded per extension module name.
STATUS: dict[str, str] = {}


def native_disabled() -> bool:
    """Return whether ``BIBR_NATIVE`` explicitly disables native accelerators."""
    return os.environ.get("BIBR_NATIVE", "1").strip().lower() in _FALSEY


def load(name: str, *, api: int) -> Any | None:
    """Import optional native extension *name* if enabled and ABI-compatible."""
    if native_disabled():
        STATUS[name] = "disabled"
        return None
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name:
            STATUS[name] = "absent"
        else:
            STATUS[name] = f"broken: {exc}"
            logger.warning(
                "Optional native extension %s failed to import (%s); using Python path", name, exc
            )
        return None
    except Exception as exc:  # noqa: BLE001 - ABI/symbol/init error must fall back cleanly
        STATUS[name] = f"broken: {exc}"
        logger.warning(
            "Optional native extension %s failed to load (%s); using Python path", name, exc
        )
        return None

    actual_api = getattr(module, "API_VERSION", None)
    if actual_api != api:
        STATUS[name] = f"incompatible (expected api {api}, got {actual_api!r})"
        logger.warning(
            "Optional native extension %s has API_VERSION=%r (expected %d); using Python path",
            name,
            actual_api,
            api,
        )
        return None

    STATUS[name] = "active"
    return module


def _installed_version() -> str | None:
    try:
        return importlib.metadata.version("bibr-native")
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_status() -> dict[str, str]:
    """Ensure every native call site has been imported and return status per extension."""
    for ext_name, consumer_module, api in MODULES:
        if ext_name not in STATUS:
            try:
                importlib.import_module(consumer_module)
            except Exception as exc:  # noqa: BLE001 - diagnostics must never crash
                STATUS.setdefault(ext_name, f"broken: {exc}")
            if ext_name not in STATUS:
                load(ext_name, api=api)
    return {ext_name: STATUS.get(ext_name, "absent") for ext_name, _, _ in MODULES}


NOT_INSTALLED = "Native accelerators: not installed (optional)"


def format_status() -> tuple[str, str]:
    """Return ``(level, message)`` where *level* is ``"ok"`` or ``"warn"``."""
    statuses = collect_status()
    total = len(MODULES)
    values = set(statuses.values())
    if values == {"active"}:
        ver = _installed_version()
        suffix = f"bibr-native {ver}" if ver else "bibr-native"
        return "ok", f"Native accelerators: {total}/{total} ({suffix})"
    if values == {"absent"}:
        return "ok", NOT_INSTALLED
    if values == {"disabled"}:
        return "ok", "Native accelerators: disabled by BIBR_NATIVE"

    active = sum(1 for state in statuses.values() if state == "active")
    issues = [f"{name}={state}" for name, state in statuses.items() if state != "active"]
    return "warn", f"Native accelerators: {active}/{total} active ({', '.join(issues)})"

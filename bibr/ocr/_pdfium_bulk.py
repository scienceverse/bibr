"""Optional per-page reads. The ordinary ctypes path works without a compiler."""

try:
    import _bibr_pdfium as reader  # type: ignore[import-not-found]
except ImportError:
    reader = None

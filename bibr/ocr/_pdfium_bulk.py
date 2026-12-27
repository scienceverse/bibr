"""Optional per-page reads. The ordinary ctypes path works without a compiler."""

from bibr.utils.native import load as _load_native

reader = _load_native("_bibr_pdfium", api=1)

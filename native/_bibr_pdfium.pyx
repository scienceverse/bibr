"""Read PDFium character data while the caller owns bibr's pdfium_lock.

Use the function pointers from the live pypdfium2 instance. A second copy
of PDFium would not share its object handles. Nothing here owns a handle,
releases the GIL, or caches page state. Unsupported bindings return None.
"""

import ctypes
import sys

import pypdfium2 as pdfium
from libc.stdint cimport uintptr_t

API_VERSION = 1


cdef struct Rect:
    float left
    float top
    float right
    float bottom


ctypedef unsigned int (*UnicodeFn)(void*, int) noexcept
ctypedef int (*BoxFn)(void*, int, double*, double*, double*, double*) noexcept
ctypedef int (*LooseFn)(void*, int, Rect*) noexcept
ctypedef int (*GeneratedFn)(void*, int) noexcept
ctypedef void* (*ObjectFn)(void*, int) noexcept


cdef uintptr_t _pointer(obj):
    return ctypes.cast(obj, ctypes.c_void_p).value or 0


cdef uintptr_t _page(textpage, int count):
    # The function signatures below use the 64-bit C calling convention.
    if sizeof(void*) != 8 or sys.platform not in ("linux", "darwin", "win32"):
        return 0
    if type(textpage) is not pdfium.PdfTextPage or not isinstance(textpage.raw, pdfium.raw.FPDF_TEXTPAGE):
        return 0
    if count <= 0 or count > 100_000 or textpage.count_chars() != count:
        return 0
    return _pointer(textpage.raw)


cdef uintptr_t _function(fn, result, tuple args=()):
    if not isinstance(fn, ctypes._CFuncPtr) or fn.restype is not result:
        return 0
    if tuple(fn.argtypes or ()) != (pdfium.raw.FPDF_TEXTPAGE, ctypes.c_int, *args):
        return 0
    return _pointer(fn)


def read_chars(textpage, int count):
    cdef void* page = <void*>_page(textpage, count)
    if not page:
        return None
    raw = pdfium.raw
    if tuple(raw.FS_RECTF._fields_) != tuple(
        (name, ctypes.c_float) for name in ("left", "top", "right", "bottom")
    ) or ctypes.sizeof(raw.FS_RECTF) != sizeof(Rect):
        return None
    ptr = ctypes.POINTER(ctypes.c_double)
    cdef UnicodeFn unicode_at = <UnicodeFn>_function(raw.FPDFText_GetUnicode, ctypes.c_uint)
    cdef BoxFn box_at = <BoxFn>_function(raw.FPDFText_GetCharBox, ctypes.c_int, (ptr, ptr, ptr, ptr))
    cdef LooseFn loose_at = <LooseFn>_function(
        raw.FPDFText_GetLooseCharBox, ctypes.c_int, (ctypes.POINTER(raw.FS_RECTF),)
    )
    cdef GeneratedFn generated_at = <GeneratedFn>_function(raw.FPDFText_IsGenerated, ctypes.c_int)
    if not (unicode_at and box_at and loose_at and generated_at):
        return None

    cdef double left, right, bottom, top
    cdef Rect rect
    cdef int i
    cdef unsigned int code
    cdef list codes = [0] * count
    cdef list boxes = [None] * count
    cdef list loose = [None] * count
    cdef bytearray generated = bytearray(count)
    for i in range(count):
        code = unicode_at(page, i)
        codes[i] = code
        if box_at(page, i, &left, &right, &bottom, &top):
            boxes[i] = (left, bottom, right, top)
        if code in (10, 13, 32):
            generated[i] = generated_at(page, i) == 1
        elif loose_at(page, i, &rect):
            loose[i] = (rect.left, rect.bottom, rect.right, rect.top)
    return codes, boxes, loose, generated


def object_ids(textpage, int count):
    """Opaque object identities for the per-page style cache."""
    cdef void* page = <void*>_page(textpage, count)
    if not page:
        return None
    raw = pdfium.raw
    cdef ObjectFn object_at = <ObjectFn>_function(raw.FPDFText_GetTextObject, raw.FPDF_PAGEOBJECT)
    if not object_at:
        return None
    cdef int i
    return [<uintptr_t>object_at(page, i) for i in range(count)]

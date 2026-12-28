"""Zstd compression and HTTP content-encoding helpers backed by PyArrow (zero extra deps).

``pyarrow`` is a core dependency of bibr and bundles ``libzstd``, producing
standard RFC-8878 Zstandard frames (magic ``28 b5 2f fd``) readable by ``zstd``,
DuckDB, Polars, browsers, curl, and ``httpx``/``zstandard``.
"""

from __future__ import annotations

from functools import lru_cache

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
DEFAULT_ZSTD_LEVEL = 3


@lru_cache(maxsize=16)
def _zstd_codec(level: int):
    import pyarrow as pa

    return pa.Codec("zstd", compression_level=level)


def zstd_compress(
    data: bytes | bytearray | memoryview, *, level: int = DEFAULT_ZSTD_LEVEL
) -> bytes:
    """Compress *data* into a standard RFC-8878 Zstandard frame."""
    return bytes(_zstd_codec(level).compress(data, asbytes=True))


def zstd_decompress(data: bytes | bytearray | memoryview) -> bytes:
    """Decompress a standard RFC-8878 Zstandard frame."""
    import pyarrow as pa

    with pa.CompressedInputStream(pa.BufferReader(data), "zstd") as stream:
        return bytes(stream.readall())


def is_zstd(data: bytes | bytearray | memoryview) -> bool:
    """Whether *data* starts with the RFC-8878 Zstandard magic bytes."""
    return len(data) >= 4 and bytes(data[:4]) == ZSTD_MAGIC


def negotiate_encoding(accept_encoding: str | None) -> str | None:
    """Choose the best supported HTTP Content-Encoding for *accept_encoding*.

    Prefers ``zstd`` over ``gzip`` when both have equal quality, respects
    explicit ``q=`` weights (including ``q=0`` refusal), and returns ``None``
    for plain identity responses.
    """
    if not accept_encoding:
        return None
    weights: dict[str, float] = {}
    for raw_part in accept_encoding.split(","):
        part = raw_part.strip()
        if not part:
            continue
        coding, *params = (piece.strip() for piece in part.split(";"))
        coding = coding.lower()
        q = 1.0
        for param in params:
            if param.lower().startswith("q="):
                try:
                    q = float(param[2:].strip())
                except ValueError:
                    q = 0.0
                break
        if coding in weights:
            weights[coding] = max(weights[coding], q)
        else:
            weights[coding] = q

    wildcard = weights.get("*", 0.0)
    zstd_q = weights.get("zstd", wildcard)
    gzip_q = weights.get("gzip", wildcard)

    # Prefer zstd on ties (faster compression, ~15-20% smaller on JSON).
    if zstd_q > 0 and zstd_q >= gzip_q:
        return "zstd"
    if gzip_q > 0:
        return "gzip"
    return None

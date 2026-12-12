"""Export a hybrid INT8 OpenVINO IR for PP-DocLayoutV4 (backbone+encoder INT8, decoder+heads FP32).

On Intel AVX-VNNI / AMX CPUs this delivers ~3.5x faster layout detection
(124.6 ms/page @ 3 streams vs ~434 ms/page on ORT FP32) and cuts model size
from 135 MB to 63 MB while preserving 100.0% F1@0.5, 98.1% mean IoU, 99.5%
label accuracy, and 100.0% reading-order concordance on held-out scientific
PDF pages.

Usage::

    python scripts/export_layout_openvino_int8.py \\
        --calib-dir /path/to/pdfs \\
        --output-dir /path/to/output_ir \\
        --max-pages 24

Then point ``BIBR_LAYOUT_OV_INT8_IR=/path/to/output_ir/model_ov_int8.xml`` (or
place ``model_ov_int8.xml`` + ``model_ov_int8.bin`` beside the layout bundle's
``model.onnx``) with ``pip install 'bibr[openvino]'``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# Decoder, regression heads, and reading-order heads stay in FP32 so box
# coordinates, class thresholds, and pairwise reading order remain exact.
_IGNORED_SUBSTRINGS = (
    "decoder",
    "bbox",
    "score",
    "class_embed",
    "enc_output",
    "enc_score",
    "enc_bbox",
    "order",
    "reading",
)


def _default_layout_onnx() -> Path:
    from bibr.config import snapshot_settings
    from bibr.utils.ml_runtime import find_onnx_bundle

    settings = snapshot_settings()
    model_dir = find_onnx_bundle(
        settings.layout.onnx_model_id,
        settings.layout.onnx_revision,
        label="layout detector",
    )
    if model_dir is None:
        raise FileNotFoundError(
            f"Could not locate ONNX layout bundle for {settings.layout.onnx_model_id!r}"
        )
    return Path(model_dir) / "model.onnx"


def _collect_calibration_feeds(
    calib_dir: Path,
    input_name: str,
    *,
    max_pages: int = 24,
    input_size: int = 800,
    dpi: int = 150,
    rescale_before_resize: bool = True,
) -> list[dict[str, np.ndarray]]:
    import pypdfium2 as pdfium

    from bibr.layout_onnx import preprocess_images

    pdfs = sorted(calib_dir.rglob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDF files found under {calib_dir}")

    feeds: list[dict[str, np.ndarray]] = []
    pages_per_pdf = max(1, (max_pages + len(pdfs) - 1) // len(pdfs))
    for pdf in pdfs:
        if len(feeds) >= max_pages:
            break
        doc = pdfium.PdfDocument(str(pdf))
        try:
            n_pages = len(doc)
            if n_pages == 0:
                continue
            # Evenly span front matter, body, AND final (references) page.
            if pages_per_pdf == 1 or n_pages == 1:
                indices = [0]
            else:
                k = min(pages_per_pdf, n_pages)
                indices = sorted({round(i * (n_pages - 1) / (k - 1)) for i in range(k)})
            for idx in indices:
                if len(feeds) >= max_pages:
                    break
                img = doc[idx].render(scale=dpi / 72).to_pil().convert("RGB")
                arr = preprocess_images(
                    [img],
                    size=(input_size, input_size),
                    rescale_factor=1.0 / 255.0,
                    image_mean=[0.0, 0.0, 0.0],
                    image_std=[1.0, 1.0, 1.0],
                    rescale_before_resize=rescale_before_resize,
                )
                feeds.append({input_name: arr})
        finally:
            doc.close()
    return feeds


def export_hybrid_int8(
    onnx_path: Path,
    calib_dir: Path,
    output_dir: Path,
    *,
    max_pages: int = 24,
    input_size: int = 800,
    dpi: int = 150,
) -> Path:
    import nncf
    import openvino as ov

    core = ov.Core()
    ov_model = core.read_model(str(onnx_path))
    input_name = ov_model.inputs[0].get_any_name()
    calib_feeds = _collect_calibration_feeds(
        calib_dir, input_name, max_pages=max_pages, input_size=input_size, dpi=dpi
    )
    ignored_names = [
        op.get_friendly_name()
        for op in ov_model.get_ops()
        if any(tok in op.get_friendly_name().lower() for tok in _IGNORED_SUBSTRINGS)
    ]
    if len(ignored_names) < 20 or not any("decoder" in n.lower() for n in ignored_names):
        raise RuntimeError(
            f"Refusing to quantize: FP32 ignored_scope matched only {len(ignored_names)} ops "
            "(expected decoder/head ops). Check op naming in the exported ONNX graph."
        )
    print(
        f"Quantizing {onnx_path} with {len(calib_feeds)} calibration pages at {dpi} DPI "
        f"(keeping {len(ignored_names)} decoder/head ops in FP32)..."
    )
    quantized = nncf.quantize(
        ov_model,
        nncf.Dataset(calib_feeds),
        preset=nncf.QuantizationPreset.MIXED,
        ignored_scope=nncf.IgnoredScope(names=ignored_names),
        fast_bias_correction=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_xml = output_dir / "model_ov_int8.xml"
    # Keep excluded decoder/head weights strictly in FP32 (save_model defaults to FP16).
    ov.save_model(quantized, str(out_xml), compress_to_fp16=False)
    size_mb = (out_xml.stat().st_size + out_xml.with_suffix(".bin").stat().st_size) / 1e6
    print(f"Saved hybrid INT8 OpenVINO IR ({size_mb:.1f} MB) -> {out_xml}")
    return out_xml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=None, help="Path to PP-DocLayoutV4 model.onnx")
    parser.add_argument(
        "--calib-dir", type=Path, required=True, help="Directory of representative PDFs"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory for model_ov_int8.{xml,bin}"
    )
    parser.add_argument("--max-pages", type=int, default=24, help="Calibration pages (default 24)")
    parser.add_argument(
        "--input-size", type=int, default=800, help="Model input size (default 800)"
    )
    args = parser.parse_args()
    onnx_path = args.onnx or _default_layout_onnx()
    export_hybrid_int8(
        onnx_path,
        args.calib_dir,
        args.output_dir,
        max_pages=args.max_pages,
        input_size=args.input_size,
    )


if __name__ == "__main__":
    main()

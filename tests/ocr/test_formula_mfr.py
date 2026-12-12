"""Unit and integration tests for Phase 2 Pix2Text MFR 1.5 display-formula specialist."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from PIL import Image

from bibr.config import GlobalSettings, OcrOptions, Settings
from bibr.input.consolidate_text import clean_formula_text, clean_text_content
from bibr.local.cli import dry_run
from bibr.local.cli.run_config import ResolvedRunConfig
from bibr.ocr.formula_mfr import (
    MFR_DEFAULT_MODEL_ID,
    MFR_MODEL_FILES,
    MfrPrediction,
    _has_trailing_token_repeat,
    crop_excluding_formula_numbers,
    has_balanced_braces,
    mfr_model_cached,
    normalize_mfr_spacing,
    resolve_mfr_model_files,
    verify_mfr_output,
)
from bibr.ocr.profiles import text_layer_identity
from bibr.pipeline.context import RunConfig
from bibr.pipeline.ocr_cache import _key as ocr_cache_key
from bibr.pipeline.stages.ocr import OcrStage
from bibr.processing_warnings import ProcessingWarning, WarningCode


class TestFormulaMfrHelpers:
    def test_normalize_mfr_spacing_rejoins_digits_scripts_and_commands(self):
        raw = r"$$ y _ { i } = \frac { 1 0 . 5 } { 2 . 1 0 } + \alpha ^ { 2 } ( x _ { 1 } , x _ { 2 } ) $$"
        assert (
            normalize_mfr_spacing(raw) == r"y_{i} = \frac{10.5}{2.10} + \alpha^{2} (x_{1}, x_{2})"
        )
        assert normalize_mfr_spacing(r"\[ E = m c ^ { 2 } \]") == r"E = m c^{2}"
        assert normalize_mfr_spacing("") == ""

    def test_has_balanced_braces_respects_escaped_braces(self):
        assert has_balanced_braces(r"\{ x \in \mathbb{R} \mid x^{2} \ge 0 \}")
        assert not has_balanced_braces(r"\frac{a}{b")
        assert not has_balanced_braces(r"a + b}")

    def test_trailing_token_repeat_detector(self):
        # 4-8 identical tokens (e.g. "}}}}", "ccccc", "\ \ \ \ ") are valid LaTeX and must NOT abort.
        assert not _has_trailing_token_repeat([5] * 4)
        assert not _has_trailing_token_repeat([5] * 8)
        assert _has_trailing_token_repeat([5] * 12)
        # Period-2 matrix patterns ("\vdots &") up to 6 columns must NOT abort; 8 cycles do.
        assert not _has_trailing_token_repeat([10, 11] * 6)
        assert _has_trailing_token_repeat([1, 2] + [10, 11] * 8)
        # Period-3 loop repeated 5 times aborts; 4 does not.
        assert not _has_trailing_token_repeat([1, 2, 3] * 4)
        assert _has_trailing_token_repeat([1, 2, 3] * 5)

    def test_verify_mfr_output_gate_rules(self):
        # Clean LaTeX matching PDF digits passes.
        ok, reason = verify_mfr_output(
            r"y = 1.5 x + 2.3",
            hit_eos=True,
            n_tokens=14,
            plain_text="y = 1.5x + 2.3",
        )
        assert ok and reason == "accept"

        # Empty, truncated, unbalanced, repeat loop rejected.
        assert verify_mfr_output("", hit_eos=True, n_tokens=0) == (False, "reject:empty")
        assert verify_mfr_output("x = 1", hit_eos=False, n_tokens=384) == (
            False,
            "reject:hit_token_cap",
        )
        assert verify_mfr_output(r"\frac{a}{b", hit_eos=True, n_tokens=10) == (
            False,
            "reject:unbalanced_braces",
        )
        assert verify_mfr_output("a + b + " * 5, hit_eos=True, n_tokens=40, plain_text="a + b") == (
            False,
            "reject:repeat_loop",
        )

        # Token runaway against short clean plain text rejected.
        assert verify_mfr_output(
            r"x = " + " + ".join(f"a_{{{i}}}" for i in range(40)),
            hit_eos=True,
            n_tokens=150,
            plain_text="x = a + b",
        ) == (False, "reject:token_runaway")

        # Severe PDF digit mismatch rejected when plain text is non-PUA.
        assert verify_mfr_output(
            r"y = 9.9 x + 8.8",
            hit_eos=True,
            n_tokens=12,
            plain_text="y = 1.2x + 3.4 + 5.6",
        ) == (False, "reject:pdf_digit_mismatch")

        # Pure vector/image formula (no plain text) is rescued cleanly.
        assert verify_mfr_output(
            r"\int_{0}^{\infty} e^{-x^{2}} dx = \frac{\sqrt{\pi}}{2}",
            hit_eos=True,
            n_tokens=28,
            plain_text=None,
        ) == (True, "accept")

        # PUA-corrupted formula skips plain-text comparison so MFR rescues it.
        assert verify_mfr_output(
            r"y = 1.5 x + 2.3",
            hit_eos=True,
            n_tokens=15,
            plain_text="y99x88",
            has_pua_glyphs=True,
        ) == (True, "accept")

    def test_crop_excluding_formula_numbers_trims_overlapping_right_and_left_tags(self):
        img = Image.new("RGB", (1000, 1000), "white")
        # Right-side equation number overlapping formula x1=900
        crop = crop_excluding_formula_numbers(
            img,
            bbox=[100, 400, 900, 460],
            formula_number_boxes=[[840, 410, 910, 450]],
            pad_px=4,
        )
        # Clipped bx1 = 838 -> x0=96, x1=842 -> width=746 (instead of 808)
        assert crop.size[0] == 746

        # Left-side equation number overlapping formula x0=100
        crop_left = crop_excluding_formula_numbers(
            img,
            bbox=[100, 400, 900, 460],
            formula_number_boxes=[[90, 410, 150, 450]],
            pad_px=4,
        )
        # Clipped bx0 = 152 -> x0=148, x1=904 -> width=756
        assert crop_left.size[0] == 756

        # Vertically distant formula number on another line must not trim the crop
        crop_unclipped = crop_excluding_formula_numbers(
            img,
            bbox=[100, 400, 900, 460],
            formula_number_boxes=[[840, 700, 910, 740]],
            pad_px=4,
        )
        assert crop_unclipped.size[0] == 808

    def test_clean_formula_text_keeps_valid_closed_array_and_drops_broken_array(self):
        valid = r"$$\begin{array}{l} y = a + b \\ z = c + d \end{array}$$"
        assert clean_formula_text(valid) == valid
        valid_tagged = r"$$\begin{array}{cc} 1 & 0 \\ 0 & 1 \end{array} \tag{2}$$"
        cleaned_tagged = clean_formula_text(valid_tagged)
        assert cleaned_tagged is not None
        assert r"\begin{array}{cc}" in cleaned_tagged and r"\tag{2}" in cleaned_tagged
        # Broken/unclosed fragments still drop identically to before.
        assert clean_formula_text(r"$$\begin{array} broken stuff") is None
        assert clean_text_content(r"$$\begin{array} broken stuff") is None
        assert clean_formula_text(r"$$\begin{array}{l} unclosed") is None
        assert clean_formula_text(r"\end{array}$$") is None


class TestMfrModelResolutionAndConfig:
    def test_resolve_local_directory_present_and_missing(self, tmp_path):
        assert resolve_mfr_model_files(str(tmp_path), None) is None
        assert not mfr_model_cached(str(tmp_path), None)

        for name in MFR_MODEL_FILES:
            (tmp_path / name).write_bytes(b"stub")
        resolved = resolve_mfr_model_files(str(tmp_path), None)
        assert resolved == tuple(tmp_path / name for name in MFR_MODEL_FILES)
        assert mfr_model_cached(str(tmp_path), None)

    def test_resolve_hub_offline_degrades_gracefully(self, monkeypatch):
        from bibr.utils import hf_cache

        def _fail(*_a, **_kw):
            raise OSError("offline")

        monkeypatch.setattr(hf_cache, "hf_download_or_cached", _fail)
        monkeypatch.setattr(hf_cache, "hub_offline", lambda: True)
        assert resolve_mfr_model_files(MFR_DEFAULT_MODEL_ID, "0" * 40) is None

    def test_ocr_options_and_cache_key_separation(self, monkeypatch):
        opts_default = OcrOptions()
        assert opts_default.formula_specialist == "auto"
        assert opts_default.formula_specialist_model_id == MFR_DEFAULT_MODEL_ID

        monkeypatch.setenv("OCR_FORMULA_SPECIALIST", "off")
        assert OcrOptions().formula_specialist == "off"

        fs = SimpleNamespace(content_sha256="abc" * 20, file_hash="abc")
        cfg = RunConfig(ocr_backend="text-layer")
        ident = text_layer_identity()

        s_auto = GlobalSettings()
        s_auto.ocr.formula_specialist = "auto"
        s_off = GlobalSettings()
        s_off.ocr.formula_specialist = "off"
        s_rev = GlobalSettings()
        s_rev.ocr.formula_specialist = "auto"
        s_rev.ocr.formula_specialist_revision = "1" * 40

        k_auto = ocr_cache_key(fs, cfg, ident, s_auto)
        k_off = ocr_cache_key(fs, cfg, ident, s_off)
        k_rev = ocr_cache_key(fs, cfg, ident, s_rev)
        assert k_auto != k_off
        assert k_auto != k_rev

    def test_dry_run_model_specs_includes_formula_specialist_for_text_layer(self, monkeypatch):
        cfg = ResolvedRunConfig(
            ocr_backend="text-layer",
            memory_mode="balanced",
            llm_backend="vllm",
            ocr_url=None,
            ocr_model=None,
            ocr_profile=None,
            ocr_summary_model="pdf-text-layer",
        )
        monkeypatch.setattr(Settings.ocr, "formula_specialist", "auto")
        specs_on = dict(dry_run._dry_run_model_specs(cfg, "geom", "ner", needs_ocr=True))
        assert "formula specialist (Pix2Text MFR 1.5)" in specs_on
        assert specs_on["formula specialist (Pix2Text MFR 1.5)"] == MFR_DEFAULT_MODEL_ID

        monkeypatch.setattr(Settings.ocr, "formula_specialist", "off")
        specs_off = dict(dry_run._dry_run_model_specs(cfg, "geom", "ner", needs_ocr=True))
        assert "formula specialist (Pix2Text MFR 1.5)" not in specs_off


class TestOcrStageFormulaSpecialistIntegration:
    @staticmethod
    def _ctx(recognizer, settings: GlobalSettings | None = None):
        rm = SimpleNamespace(ensure_formula_mfr=MagicMock(return_value=recognizer))
        return SimpleNamespace(
            settings=settings or GlobalSettings(),
            resources=rm,
            scratch={},
        )

    async def test_upgrades_display_formula_and_rescues_unread_pua_formula(self):
        preds = iter(
            [
                MfrPrediction(r"y = a + b x", r"y = a + b x", n_tokens=8, hit_eos=True),
                MfrPrediction(
                    r"\alpha = \beta + 1", r"\alpha = \beta + 1", n_tokens=10, hit_eos=True
                ),
            ]
        )
        recognizer = SimpleNamespace(recognize=lambda crop: next(preds))
        ctx = self._ctx(recognizer)

        # Page has: a text block containing an inline_formula (must be skipped!),
        # a plain display_formula, a formula_number, and a PUA-rejected unread display_formula.
        page_regions = [
            {
                "label": "text",
                "task_type": "text",
                "bbox_2d": [50, 50, 950, 150],
                "content": "Some body text with inline math.",
                "_native_text_used": True,
            },
            {
                "label": "inline_formula",
                "task_type": "formula",
                "bbox_2d": [200, 70, 260, 95],
                "content": "x = 1",
                "_native_text_used": True,
                "_formula_source": "text_layer",
                "_text_layer_kind": "formula_plain",
            },
            {
                "label": "display_formula",
                "task_type": "formula",
                "bbox_2d": [150, 200, 820, 260],
                "content": "y = a + bx",
                "_text_layer_formula_plain": "y = a + bx",
                "_native_text_used": True,
                "_formula_source": "text_layer",
                "_text_layer_kind": "formula_plain",
            },
            {
                "label": "formula_number",
                "task_type": "text",
                "bbox_2d": [850, 210, 910, 250],
                "content": "(1)",
                "_native_text_used": True,
            },
            {
                "label": "display_formula",
                "task_type": "formula",
                "bbox_2d": [150, 320, 820, 380],
                "content": "",
                "_text_layer_formula_plain": "a b 1",
                "_private_use_dropped": 2,
                "_native_gate": "pua_math_glyph",
                "_text_layer_unread": True,
                "_text_layer_kind": "unread",
            },
        ]
        fs = SimpleNamespace(
            path=Path("demo.pdf"),
            layout_results=[page_regions],
            page_images=[Image.new("RGB", (600, 800), "white")],
            page_indices=[0],
            pdf_inspection=SimpleNamespace(pages=[SimpleNamespace(index=0, text_layer_ok=True)]),
            warnings=[
                ProcessingWarning(
                    WarningCode.TEXT_LAYER_FORMULA_TEXT,
                    "2 formula region(s) were read from the PDF text layer as plain text, not LaTeX",
                ),
                ProcessingWarning(
                    WarningCode.TEXT_LAYER_REGION_UNREAD,
                    "page 1: 1 region(s) have no usable text in the PDF text layer and are empty without OCR (display_formula x1)",
                ),
            ],
        )

        await OcrStage._run_formula_specialist(ctx, [fs])

        # Inline formula inside text block was untouched.
        assert page_regions[1]["_formula_source"] == "text_layer"
        # Display formula 1 upgraded to verified LaTeX.
        assert page_regions[2]["content"] == r"y = a + b x"
        assert page_regions[2]["_formula_source"] == "mfr"
        assert page_regions[2]["_text_layer_kind"] == "formula_latex"
        assert page_regions[2]["_native_text_used"] is True
        # PUA-unread display formula 2 rescued cleanly!
        assert page_regions[4]["content"] == r"\alpha = \beta + 1"
        assert page_regions[4]["_formula_source"] == "mfr"
        assert page_regions[4]["_text_layer_kind"] == "formula_latex"
        assert page_regions[4]["_native_text_used"] is True
        assert "_text_layer_unread" not in page_regions[4]

        # Warnings reconciled: TEXT_LAYER_REGION_UNREAD dropped; TEXT_LAYER_FORMULA_TEXT updated to 1 (inline).
        codes = [w.code for w in fs.warnings]
        assert WarningCode.TEXT_LAYER_REGION_UNREAD not in codes
        assert codes == [WarningCode.TEXT_LAYER_FORMULA_TEXT]
        assert fs.warnings[0].message.startswith("1 formula region(s)")

    async def test_gate_rejection_keeps_plain_text_fallback(self):
        recognizer = SimpleNamespace(
            recognize=lambda crop: MfrPrediction(
                r"\frac{a}{b", r"\frac{a}{b", n_tokens=6, hit_eos=True
            )
        )
        ctx = self._ctx(recognizer)
        page_regions = [
            {
                "label": "display_formula",
                "task_type": "formula",
                "bbox_2d": [150, 200, 820, 260],
                "content": "y = a / b",
                "_text_layer_formula_plain": "y = a / b",
                "_native_text_used": True,
                "_formula_source": "text_layer",
                "_text_layer_kind": "formula_plain",
            }
        ]
        fs = SimpleNamespace(
            path=Path("demo.pdf"),
            layout_results=[page_regions],
            page_images=[Image.new("RGB", (600, 800), "white")],
            page_indices=[0],
            pdf_inspection=SimpleNamespace(pages=[SimpleNamespace(index=0, text_layer_ok=True)]),
            warnings=[],
        )

        await OcrStage._run_formula_specialist(ctx, [fs])

        assert page_regions[0]["content"] == "y = a / b"
        assert page_regions[0]["_formula_source"] == "text_layer"
        assert page_regions[0]["_text_layer_kind"] == "formula_plain"
        assert page_regions[0]["_mfr_gate"] == "reject:unbalanced_braces"

    async def test_no_display_formulas_never_loads_model_and_missing_model_blocks_cache(self):
        # 1. Zero display formulas -> ensure_formula_mfr never called.
        ctx = self._ctx(recognizer=None)
        fs_plain = SimpleNamespace(
            path=Path("prose.pdf"),
            layout_results=[
                [
                    {
                        "label": "text",
                        "task_type": "text",
                        "bbox_2d": [50, 50, 950, 200],
                        "content": "Hello world.",
                        "_native_text_used": True,
                    }
                ]
            ],
            page_images=[Image.new("RGB", (600, 800), "white")],
            page_indices=[0],
            pdf_inspection=SimpleNamespace(pages=[SimpleNamespace(index=0, text_layer_ok=True)]),
            warnings=[],
        )
        await OcrStage._run_formula_specialist(ctx, [fs_plain])
        ctx.resources.ensure_formula_mfr.assert_not_called()
        assert not ctx.scratch.get("formula_specialist_missing_files")

        # 2. Has display formula but model unavailable -> recorded so OCR cache isn't poisoned.
        fs_eq = SimpleNamespace(
            path=Path("math.pdf"),
            layout_results=[
                [
                    {
                        "label": "display_formula",
                        "task_type": "formula",
                        "bbox_2d": [150, 200, 820, 260],
                        "content": "x = 1",
                        "_native_text_used": True,
                        "_formula_source": "text_layer",
                    }
                ]
            ],
            page_images=[Image.new("RGB", (600, 800), "white")],
            page_indices=[0],
            pdf_inspection=SimpleNamespace(pages=[SimpleNamespace(index=0, text_layer_ok=True)]),
            warnings=[],
        )
        await OcrStage._run_formula_specialist(ctx, [fs_eq])
        ctx.resources.ensure_formula_mfr.assert_called_once()
        assert id(fs_eq) in ctx.scratch["formula_specialist_missing_files"]

    async def test_uses_recognize_batch_and_falls_back_per_item_on_batch_error(self):
        import numpy as np

        from bibr.ocr.formula_mfr import Pix2TextMfrRecognizer

        # LUT preprocessing must be bit-identical to float32 formula.
        arr = np.arange(384 * 384 * 3, dtype=np.uint8).reshape(384, 384, 3)
        img = Image.fromarray(arr, mode="RGB")
        got = Pix2TextMfrRecognizer.preprocess(img)
        ref = np.ascontiguousarray(
            np.transpose((arr.astype(np.float32) / 255.0 - 0.5) / 0.5, (2, 0, 1))[None, ...]
        )
        assert np.array_equal(got, ref)

        # 1. Batch fast-path invoked when >1 formula and recognize_batch exists.
        batch_calls: list[int] = []

        def _rec_batch(crops):
            batch_calls.append(len(crops))
            return [
                MfrPrediction(f"x = {i + 1}", f"x = {i + 1}", n_tokens=4, hit_eos=True)
                for i in range(len(crops))
            ]

        rec_ok = SimpleNamespace(recognize=MagicMock(), recognize_batch=_rec_batch)
        regs = [
            {
                "label": "display_formula",
                "task_type": "formula",
                "bbox_2d": [100, 100 + i * 100, 800, 160 + i * 100],
                "content": f"x = {i + 1}",
                "_text_layer_formula_plain": f"x = {i + 1}",
                "_native_text_used": True,
                "_formula_source": "text_layer",
                "_text_layer_kind": "formula_plain",
            }
            for i in range(2)
        ]
        fs = SimpleNamespace(
            path=Path("batch.pdf"),
            layout_results=[regs],
            page_images=[Image.new("RGB", (600, 800), "white")],
            page_indices=[0],
            pdf_inspection=SimpleNamespace(pages=[SimpleNamespace(index=0, text_layer_ok=True)]),
            warnings=[],
        )
        await OcrStage._run_formula_specialist(self._ctx(rec_ok), [fs])
        assert batch_calls == [2]
        rec_ok.recognize.assert_not_called()
        assert [r["_formula_source"] for r in regs] == ["mfr", "mfr"]

        # 2. If recognize_batch fails, falls back per formula without losing healthy ones.
        per_item = iter([MfrPrediction("y = 2", "y = 2", n_tokens=4, hit_eos=True)])

        def _rec_one(_crop):
            return next(per_item)

        rec_fb = SimpleNamespace(
            recognize=_rec_one,
            recognize_batch=lambda _crops: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        regs2 = [
            {
                "label": "display_formula",
                "task_type": "formula",
                "bbox_2d": [100, 100 + i * 100, 800, 160 + i * 100],
                "content": "y = 2",
                "_text_layer_formula_plain": "y = 2",
                "_native_text_used": True,
                "_formula_source": "text_layer",
                "_text_layer_kind": "formula_plain",
            }
            for i in range(2)
        ]
        fs2 = SimpleNamespace(
            path=Path("fb.pdf"),
            layout_results=[regs2],
            page_images=[Image.new("RGB", (600, 800), "white")],
            page_indices=[0],
            pdf_inspection=SimpleNamespace(pages=[SimpleNamespace(index=0, text_layer_ok=True)]),
            warnings=[],
        )
        await OcrStage._run_formula_specialist(self._ctx(rec_fb), [fs2])
        assert regs2[0]["_formula_source"] == "mfr"
        assert regs2[1]["_mfr_gate"] == "error"

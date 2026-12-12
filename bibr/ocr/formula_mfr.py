"""Lightweight ONNX display-formula recognizer (Pix2Text MFR 1.5, pure ORT).

Runs on CPU (or CUDA when ``onnxruntime-gpu`` is installed) with zero PyTorch
or ``transformers`` dependencies — only ``onnxruntime``, ``tokenizers``,
``numpy``, and ``PIL`` (all core ``bibr`` dependencies).

Intended for ``--ocr text-layer`` (default/lite mode): standalone
``display_formula`` regions are cropped directly from the 100 DPI page images
that ``LayoutStage`` already rendered, adjacent ``formula_number`` boxes are
trimmed out, and the resulting LaTeX is checked by a deterministic PDF
verification gate before replacing the plain text-layer reading.

Weights are pinned to a specific Hugging Face commit and auto-downloaded on
first use via :func:`bibr.utils.hf_cache.hf_download_or_cached` (~120 MB total,
MIT license). When the model cannot be downloaded (e.g. ``HF_HUB_OFFLINE=1``
before first fetch), the caller degrades gracefully to the text-layer plain
formula reading.
"""

from __future__ import annotations

import gc
import logging
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

MFR_DEFAULT_MODEL_ID = "strangelab/pix2text-mfr-1.5-onnx-cache"
MFR_DEFAULT_REVISION = "876b9db2c04562782a112fa036f8e2abec20e431"
MFR_ENCODER_FILE = "encoder_model.onnx"
MFR_DECODER_FILE = "decoder_model_merged.onnx"
MFR_TOKENIZER_FILE = "tokenizer.json"
MFR_MODEL_FILES: tuple[str, ...] = (MFR_ENCODER_FILE, MFR_DECODER_FILE, MFR_TOKENIZER_FILE)
MFR_NORMALIZER_VERSION = "p2t-mfr15-v1"

_IMAGE_SIZE = 384
_DEFAULT_BOS_ID = 1
_DEFAULT_EOS_ID = 2
_DEFAULT_HEADS = 8
_DEFAULT_HEAD_DIM = 32
_DEFAULT_MAX_TOKENS = 512

# Repetition-loop detector during autoregressive decoding: abort early if the
# last k tokens repeat consecutively enough times to signal a decode loop
# (strictly higher thresholds for k=1 and k=2 so valid LaTeX like "}}}}",
# "\begin{array}{ccccc}", "\ \ \ \ \ ", or matrix rows "\vdots & ..." never abort).
_REPEAT_MAX_PERIOD = 16
_REPEAT_MIN_CYCLES_K1 = 12
_REPEAT_MIN_CYCLES_K2 = 8
_REPEAT_MIN_CYCLES_DEFAULT = 5

_SPACED_DIGITS_RE = re.compile(r"(?<=\d)\s+(?=\d)")
_SPACED_DECIMAL_RE = re.compile(r"(?<=\d)\s*\.\s*(?=\d)")
_SCRIPT_BRACE_RE = re.compile(r"\s*([_^])\s*\{\s*")
_CMD_BRACE_RE = re.compile(r"(\\[A-Za-z]+)\s+\{")
_OPEN_BRACE_SPACE_RE = re.compile(r"\{\s+")
_CLOSE_BRACE_SPACE_RE = re.compile(r"\s+\}")
_ADJ_BRACE_SPACE_RE = re.compile(r"\}\s+\{")
_OPEN_PAREN_SPACE_RE = re.compile(r"\(\s+")
_CLOSE_PAREN_SPACE_RE = re.compile(r"\s+\)")
_OPEN_BRACKET_SPACE_RE = re.compile(r"\[\s+")
_CLOSE_BRACKET_SPACE_RE = re.compile(r"\s+\]")
_COMMA_SPACE_RE = re.compile(r"\s+,")
_MULTI_SPACE_RE = re.compile(r"\s+")
_REPEAT_SUBSTR_RE = re.compile(r"(.{6,25})\1{3,}")
_TAG_RE = re.compile(r"\\tag\*?\s*\{[^{}]*\}")
_DIGIT_RUN_RE = re.compile(r"\d+(?:\.\d+)?")


@dataclass(frozen=True)
class MfrPrediction:
    """Raw and normalized output from one Pix2Text MFR 1.5 recognition call."""

    latex: str
    raw_latex: str
    n_tokens: int
    hit_eos: bool
    aborted_repeat: bool = False


def resolve_mfr_model_files(
    model_id: str = MFR_DEFAULT_MODEL_ID,
    revision: str | None = MFR_DEFAULT_REVISION,
) -> tuple[Path, Path, Path] | None:
    """Resolve ``(encoder, decoder, tokenizer)`` paths, auto-downloading from Hub if needed.

    Accepts either a Hugging Face Hub repo id (``org/repo``) or a local
    directory containing ``encoder_model.onnx``, ``decoder_model_merged.onnx``,
    and ``tokenizer.json``. Returns ``None`` (logging once) when the files are
    unavailable (offline without cache, missing local path, or Hub error) so
    callers degrade cleanly to plain text-layer formulas.
    """
    if not model_id:
        return None
    from bibr.utils.ml_runtime import is_hub_repo_id

    if not is_hub_repo_id(model_id, warn=False):
        root = Path(model_id).expanduser()
        paths = tuple(root / name for name in MFR_MODEL_FILES)
        if all(p.is_file() for p in paths):
            return paths[0], paths[1], paths[2]
        logger.warning(
            "Local formula specialist directory %s is missing required files (%s); "
            "falling back to text-layer plain formulas",
            root,
            ", ".join(p.name for p in paths if not p.is_file()),
        )
        return None

    from bibr.utils.hf_cache import hf_download_or_cached, hub_offline

    try:
        resolved = tuple(
            Path(hf_download_or_cached(model_id, name, revision)) for name in MFR_MODEL_FILES
        )
    except Exception as exc:  # noqa: BLE001 — degrade gracefully to plain formulas
        reason = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
        if hub_offline():
            logger.warning(
                "Display formula specialist (%s@%s) is not in the Hub cache and "
                "HF_HUB_OFFLINE is set (%s); falling back to text-layer plain formulas",
                model_id,
                (revision or "main")[:8],
                reason,
            )
        else:
            logger.warning(
                "Could not download display formula specialist (%s@%s): %s; "
                "falling back to text-layer plain formulas",
                model_id,
                (revision or "main")[:8],
                reason,
            )
        return None
    return resolved[0], resolved[1], resolved[2]


def mfr_model_cached(
    model_id: str = MFR_DEFAULT_MODEL_ID,
    revision: str | None = MFR_DEFAULT_REVISION,
) -> bool:
    """True when all MFR model files are already available locally without network access."""
    if not model_id:
        return False
    from bibr.utils.ml_runtime import is_hub_repo_id

    if not is_hub_repo_id(model_id, warn=False):
        root = Path(model_id).expanduser()
        return all((root / name).is_file() for name in MFR_MODEL_FILES)

    from bibr.utils.hf_cache import cached_at_pinned_revision

    try:
        return all(
            cached_at_pinned_revision(model_id, name, revision) is not None
            for name in MFR_MODEL_FILES
        )
    except Exception:  # noqa: BLE001
        return False


def normalize_mfr_spacing(latex: str) -> str:
    """Rejoin TrOCR-style spaced digits, decimals, scripts, and LaTeX command braces."""
    if not latex:
        return ""
    from bibr.ocr.normalization import strip_one_balanced_formula_wrapper

    s = strip_one_balanced_formula_wrapper(latex.strip(), single_dollar=True).strip()
    if not s:
        return ""
    for _ in range(4):
        s = _SPACED_DIGITS_RE.sub("", s)
        s = _SPACED_DECIMAL_RE.sub(".", s)
    s = _SCRIPT_BRACE_RE.sub(r"\1{", s)
    s = _CMD_BRACE_RE.sub(r"\1{", s)
    s = _OPEN_BRACE_SPACE_RE.sub("{", s)
    s = _CLOSE_BRACE_SPACE_RE.sub("}", s)
    s = _ADJ_BRACE_SPACE_RE.sub("}{", s)
    s = _OPEN_PAREN_SPACE_RE.sub("(", s)
    s = _CLOSE_PAREN_SPACE_RE.sub(")", s)
    s = _OPEN_BRACKET_SPACE_RE.sub("[", s)
    s = _CLOSE_BRACKET_SPACE_RE.sub("]", s)
    s = _COMMA_SPACE_RE.sub(",", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def has_balanced_braces(latex: str) -> bool:
    """True when unescaped ``{`` and ``}`` delimiters in *latex* are balanced."""
    cleaned = latex.replace(r"\{", "").replace(r"\}", "")
    depth = 0
    for ch in cleaned:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _plain_digit_runs_and_len(plain_text: str | None) -> tuple[list[str], int]:
    """Extract digit runs and visible non-PUA char count from text-layer plain text."""
    if not plain_text:
        return [], 0
    visible = [
        ch
        for ch in plain_text
        if not ch.isspace() and ord(ch) >= 32 and not (0xE000 <= ord(ch) <= 0xF8FF)
    ]
    joined = "".join(visible)
    return _DIGIT_RUN_RE.findall(joined), len(visible)


def verify_mfr_output(
    latex: str,
    *,
    hit_eos: bool,
    n_tokens: int,
    plain_text: str | None = None,
    has_pua_glyphs: bool = False,
) -> tuple[bool, str]:
    """Deterministic verification gate for Pix2Text MFR 1.5 LaTeX output.

    Prevents hallucinated decode loops, truncated formulas, unbalanced LaTeX,
    and severe numeric drift from replacing a readable PDF text-layer formula.
    When *plain_text* is empty (e.g., an equation drawn as PDF vector paths or
    an embedded raster image) or *has_pua_glyphs* is True (broken legacy math
    font where plain text lost glyphs), the text-layer comparison checks are
    skipped so MFR can rescue formulas the text layer could not read.
    """
    if not latex or len(latex) < 2:
        return False, "reject:empty"
    if not hit_eos:
        return False, "reject:hit_token_cap"
    if not has_balanced_braces(latex):
        return False, "reject:unbalanced_braces"
    if _REPEAT_SUBSTR_RE.search(latex):
        return False, "reject:repeat_loop"

    if not has_pua_glyphs:
        pdf_digits, n_pdf_chars = _plain_digit_runs_and_len(plain_text)
        if n_pdf_chars >= 5 and n_tokens > max(120, n_pdf_chars * 8):
            return False, "reject:token_runaway"
        if len(pdf_digits) >= 2:
            cleaned = normalize_mfr_spacing(_TAG_RE.sub("", latex))
            mfr_digits = _DIGIT_RUN_RE.findall(cleaned)
            pdf_d_chars = Counter("".join(pdf_digits))
            mfr_d_chars = Counter("".join(mfr_digits))
            overlap = sum((pdf_d_chars & mfr_d_chars).values())
            recall = overlap / max(1, sum(pdf_d_chars.values()))
            if recall < 0.50:
                return False, "reject:pdf_digit_mismatch"
    return True, "accept"


def crop_excluding_formula_numbers(
    page_img: Image.Image,
    bbox: Sequence[float],
    formula_number_boxes: Sequence[Sequence[float]] = (),
    *,
    pad_px: int = 4,
) -> Image.Image:
    """Crop a ``display_formula`` region from *page_img*, trimming adjacent ``formula_number`` boxes.

    *bbox* and *formula_number_boxes* are in 0..1000 layout coordinates.
    Trimming overlapping right/left equation-number boxes prevents MFR from
    folding ``(1)`` into the formula body before :func:`merge_formula_numbers`
    appends ``\\tag{1}``.
    """
    bx0, by0, bx1, by1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bh = max(1.0, by1 - by0)
    b_mid_x = (bx0 + bx1) / 2.0
    for nb in formula_number_boxes:
        if len(nb) < 4:
            continue
        nx0, ny0, nx1, ny1 = float(nb[0]), float(nb[1]), float(nb[2]), float(nb[3])
        nh = max(1.0, ny1 - ny0)
        v_ov = max(0.0, min(by1, ny1) - max(by0, ny0))
        if v_ov <= 0.3 * min(bh, nh):
            continue
        if nx0 > b_mid_x and nx0 < bx1:
            bx1 = max(bx0 + 10.0, nx0 - 2.0)
        elif nx1 < b_mid_x and nx1 > bx0:
            bx0 = min(bx1 - 10.0, nx1 + 2.0)

    width, height = page_img.size
    x0 = max(0, int(round(bx0 * width / 1000.0)) - pad_px)
    y0 = max(0, int(round(by0 * height / 1000.0)) - pad_px)
    x1 = min(width, int(round(bx1 * width / 1000.0)) + pad_px)
    y1 = min(height, int(round(by1 * height / 1000.0)) + pad_px)
    return page_img.crop((x0, y0, max(x0 + 2, x1), max(y0 + 2, y1)))


def _has_trailing_token_repeat(token_ids: list[int]) -> bool:
    """True when the suffix of *token_ids* is a period-k decode loop."""
    n = len(token_ids)
    if n < _REPEAT_MIN_CYCLES_DEFAULT:
        return False
    max_k = min(_REPEAT_MAX_PERIOD, n // _REPEAT_MIN_CYCLES_DEFAULT)
    for k in range(1, max_k + 1):
        min_cycles = (
            _REPEAT_MIN_CYCLES_K1
            if k == 1
            else (_REPEAT_MIN_CYCLES_K2 if k == 2 else _REPEAT_MIN_CYCLES_DEFAULT)
        )
        if n < k * min_cycles:
            continue
        unit = token_ids[n - k : n]
        matched = True
        for cycle in range(2, min_cycles + 1):
            start = n - cycle * k
            if token_ids[start : start + k] != unit:
                matched = False
                break
        if matched:
            return True
    return False


class Pix2TextMfrRecognizer:
    """Pure ONNX Runtime inference wrapper for Pix2Text MFR 1.5 (KV-cached TrOCR)."""

    def __init__(
        self,
        *,
        model_id: str = MFR_DEFAULT_MODEL_ID,
        revision: str | None = MFR_DEFAULT_REVISION,
        device: str | None = None,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
    ) -> None:
        self._model_id = model_id
        self._revision = revision
        self._max_tokens = max(32, int(max_tokens))
        self._enc: Any = None
        self._dec: Any = None
        self._tok: Any = None
        self._dec_in_names: list[str] = []
        self._dec_out_names: list[str] = []
        self._has_branch = False
        self._n_layers = 0
        self._n_heads = _DEFAULT_HEADS
        self._head_dim = _DEFAULT_HEAD_DIM
        self._bos_id = _DEFAULT_BOS_ID
        self._eos_id = _DEFAULT_EOS_ID
        self._device = "cpu"
        self._loaded = False
        self._load(device)

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return self._device

    def _load(self, device: str | None) -> None:
        files = resolve_mfr_model_files(self._model_id, self._revision)
        if files is None:
            return
        enc_path, dec_path, tok_path = files

        import onnxruntime as ort
        from tokenizers import Tokenizer

        from bibr.utils.onnx_providers import (
            apply_cpu_memory,
            apply_cpu_threading,
            get_ort_providers,
            open_ort_session,
            selected_device,
        )

        enable_cuda = device != "cpu"
        providers = get_ort_providers(enable_cuda=enable_cuda, model_name="formula_mfr")
        sel_dev = selected_device(providers)
        opts = ort.SessionOptions()
        if sel_dev == "cpu":
            apply_cpu_threading(opts)
            apply_cpu_memory(opts)
        enc_session = open_ort_session(ort, enc_path, opts, providers)
        dec_opts = ort.SessionOptions()
        if sel_dev == "cpu":
            apply_cpu_threading(dec_opts)
            apply_cpu_memory(dec_opts)
        dec_session = open_ort_session(ort, dec_path, dec_opts, providers)
        tokenizer = Tokenizer.from_file(str(tok_path))

        dec_inputs = dec_session.get_inputs()
        dec_in_names = [inp.name for inp in dec_inputs]
        dec_out_names = [out.name for out in dec_session.get_outputs()]
        n_layers = sum(1 for name in dec_in_names if name.endswith(".decoder.key"))
        n_heads = _DEFAULT_HEADS
        head_dim = _DEFAULT_HEAD_DIM
        for inp in dec_inputs:
            if inp.name == "past_key_values.0.decoder.key" and len(inp.shape) == 4:
                if isinstance(inp.shape[1], int) and inp.shape[1] > 0:
                    n_heads = inp.shape[1]
                if isinstance(inp.shape[3], int) and inp.shape[3] > 0:
                    head_dim = inp.shape[3]
                break

        self._enc = enc_session
        self._dec = dec_session
        self._tok = tokenizer
        self._dec_in_names = dec_in_names
        self._dec_out_names = dec_out_names
        self._has_branch = "use_cache_branch" in dec_in_names
        self._n_layers = n_layers
        self._n_heads = n_heads
        self._head_dim = head_dim
        self._device = sel_dev
        self._loaded = True
        logger.info(
            "Pix2TextMfrRecognizer ready (%s@%s, device=%s, layers=%d)",
            self._model_id,
            (self._revision or "main")[:8],
            self._device,
            self._n_layers,
        )

    def unload(self) -> None:
        """Release ONNX Runtime sessions and reclaim arena memory."""
        if not self._loaded:
            return
        self._enc = None
        self._dec = None
        self._tok = None
        self._loaded = False
        gc.collect()
        logger.info("Pix2TextMfrRecognizer unloaded (device=%s)", self._device)

    @staticmethod
    def preprocess(crop: Image.Image) -> np.ndarray:
        """Resize *crop* to 384x384 RGB and normalize to ``[-1, 1]`` NCHW float32."""
        from PIL import Image as PilImage

        resample = getattr(PilImage, "Resampling", PilImage).BICUBIC
        im = crop.convert("RGB").resize((_IMAGE_SIZE, _IMAGE_SIZE), resample)
        arr = (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5
        return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...])

    def recognize(self, crop: Image.Image, *, max_tokens: int | None = None) -> MfrPrediction:
        """Recognize a single cropped display formula image into LaTeX."""
        if not self._loaded or self._enc is None or self._dec is None or self._tok is None:
            raise RuntimeError("Pix2TextMfrRecognizer is not loaded")

        cap = max(1, int(max_tokens)) if max_tokens is not None else self._max_tokens
        pixel_values = self.preprocess(crop)
        enc_hidden = self._enc.run(None, {"pixel_values": pixel_values})[0]

        empty_kv = np.zeros((1, self._n_heads, 0, self._head_dim), dtype=np.float32)
        past: dict[str, np.ndarray] = {}
        for layer in range(self._n_layers):
            past[f"past_key_values.{layer}.decoder.key"] = empty_kv
            past[f"past_key_values.{layer}.decoder.value"] = empty_kv
            past[f"past_key_values.{layer}.encoder.key"] = empty_kv
            past[f"past_key_values.{layer}.encoder.value"] = empty_kv

        cur_token = self._bos_id
        out_ids: list[int] = []
        hit_eos = False
        aborted_repeat = False
        for step in range(cap):
            feed: dict[str, Any] = {
                "input_ids": np.array([[cur_token]], dtype=np.int64),
                "encoder_hidden_states": enc_hidden,
                **past,
            }
            if self._has_branch:
                feed["use_cache_branch"] = np.array([step > 0], dtype=bool)
            outs = self._dec.run(None, feed)
            logits = outs[0]
            for idx, out_name in enumerate(self._dec_out_names[1:], start=1):
                past_name = out_name.replace("present.", "past_key_values.")
                if step == 0 or ".decoder." in out_name:
                    past[past_name] = outs[idx]
            nxt = int(logits[0, -1].argmax())
            if nxt == self._eos_id:
                hit_eos = True
                break
            out_ids.append(nxt)
            cur_token = nxt
            if _has_trailing_token_repeat(out_ids):
                aborted_repeat = True
                break

        raw_latex = self._tok.decode(out_ids, skip_special_tokens=True).strip()
        normalized = normalize_mfr_spacing(raw_latex)
        return MfrPrediction(
            latex=normalized,
            raw_latex=raw_latex,
            n_tokens=len(out_ids),
            hit_eos=hit_eos,
            aborted_repeat=aborted_repeat,
        )

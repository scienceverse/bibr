"""Lightweight ONNX display-formula recognizer (Pix2Text MFR 1.5, pure ORT).

Runs on CPU (or CUDA when ``onnxruntime-gpu`` is installed) with zero PyTorch
or ``transformers`` dependencies — only ``onnxruntime``, ``tokenizers``,
``numpy``, and ``PIL`` (all core ``bibr`` dependencies).

Intended for ``--ocr text-layer`` (default standard mode): standalone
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

import contextlib
import gc
import logging
import re
import threading
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from bibr.utils.gpu_fault import local_cuda, raise_if_gpu_lost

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
_DEFAULT_ENC_DIM = 384
_DEFAULT_MAX_TOKENS = 512
_CPU_BATCH_SIZE = 4
_CUDA_BATCH_SIZE = 16

# Bit-identical 256-entry float32 LUT for ``(x / 255.0 - 0.5) / 0.5``.
_MFR_NORM_LUT = ((np.arange(256, dtype=np.float32) / 255.0 - 0.5) / 0.5).astype(np.float32)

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

    from bibr.utils.hf_cache import FETCH_MODELS_HINT, hf_download_or_cached, hub_offline

    # Which setting to correct, for a model that is not bibr's own.
    source = "" if model_id == MFR_DEFAULT_MODEL_ID else ", set by OCR_FORMULA_SPECIALIST_MODEL_ID"
    try:
        resolved = tuple(
            Path(hf_download_or_cached(model_id, name, revision)) for name in MFR_MODEL_FILES
        )
    except Exception as exc:  # noqa: BLE001 — degrade gracefully to plain formulas
        reason = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
        if hub_offline():
            logger.warning(
                "Display formula specialist (%s@%s%s) is not in the Hub cache and "
                "HF_HUB_OFFLINE is set (%s); falling back to text-layer plain formulas. %s",
                model_id,
                (revision or "main")[:8],
                source,
                reason,
                FETCH_MODELS_HINT,
            )
        else:
            logger.warning(
                "Could not download display formula specialist (%s@%s%s): %s; "
                "falling back to text-layer plain formulas",
                model_id,
                (revision or "main")[:8],
                source,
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
        self._dec_prefill: Any = None
        self._dec_step: Any = None
        self._split_mode = False
        self._split_has_argmax = False
        self._enc_out_name = "last_hidden_state"
        self._gpu_device_id = 0
        self._tok: Any = None
        self._dec_in_names: list[str] = []
        self._dec_out_names: list[str] = []
        self._step0_out_names: list[str] = []
        self._step0_past_names: list[str] = []
        self._stepn_out_names: list[str] = []
        self._stepn_past_names: list[str] = []
        self._enc_past_names: list[str] = []
        self._has_branch = False
        self._n_layers = 0
        self._n_heads = _DEFAULT_HEADS
        self._head_dim = _DEFAULT_HEAD_DIM
        self._enc_dim = _DEFAULT_ENC_DIM
        self._bos_id = _DEFAULT_BOS_ID
        self._eos_id = _DEFAULT_EOS_ID
        self._ort: Any = None
        self._ov_false: Any = None
        self._ov_true: Any = None
        self._ov_bos1: Any = None
        self._ov_empty_kv1: Any = None
        self._ov_dummy_enc1: Any = None
        self._step_shrink_lock = threading.Lock()
        self._cpu_step_calls_since_shrink = 0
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

        from bibr.utils.onnx_graph_opt import prepare_mfr_split_decoders
        from bibr.utils.onnx_providers import create_session

        enc_session, enc_dev = create_session(
            enc_path,
            device=device,
            model_name="formula_mfr_encoder",
            disable_cpu_arena=False,
            allow_coreml=False,
            allow_openvino=False,
            allow_mlx=False,
        )
        split_paths = prepare_mfr_split_decoders(
            dec_path, target_device=enc_dev, append_argmax=True
        )
        pre_session = stp_session = None
        dec_session = None
        dec_dev = enc_dev
        if split_paths is not None:
            pre_path, stp_path = split_paths
            loading_path: Path | None = None
            try:
                loading_path = pre_path
                pre_session, pre_dev = create_session(
                    pre_path,
                    device=enc_dev,
                    model_name="formula_mfr_decoder_prefill",
                    disable_cpu_arena=False,
                    allow_coreml=False,
                    allow_openvino=False,
                    allow_mlx=False,
                    allow_graph_opt=False,
                )
                loading_path = stp_path
                stp_session, stp_dev = create_session(
                    stp_path,
                    device=enc_dev,
                    model_name="formula_mfr_decoder_step",
                    disable_cpu_arena=False,
                    allow_coreml=False,
                    allow_openvino=False,
                    allow_mlx=False,
                    allow_graph_opt=False,
                    cpu_intra_threads=1,
                )
                dec_session = pre_session
                dec_dev = "cuda" if pre_dev == "cuda" and stp_dev == "cuda" else "cpu"
            except Exception as exc:  # noqa: BLE001 — fall back to merged decoder
                raise_if_gpu_lost()
                logger.warning(
                    "Split MFR decoder load failed for %s (%s); falling back to merged decoder",
                    loading_path.name if loading_path is not None else "split",
                    exc,
                )
                msg = str(exc).lower()
                is_corrupt = (
                    not isinstance(exc, MemoryError)
                    and "out of memory" not in msg
                    and "failed to allocate" not in msg
                    and any(
                        tok in msg
                        for tok in (
                            "protobuf",
                            "invalid_protobuf",
                            "invalid_graph",
                            "corrupt",
                            "parse",
                            "eof",
                            "truncat",
                        )
                    )
                )
                if is_corrupt and loading_path is not None:
                    with contextlib.suppress(OSError):
                        loading_path.unlink()
                pre_session = stp_session = None
                dec_session = None

        if dec_session is None:
            dec_session, dec_dev = create_session(
                dec_path,
                device=device,
                model_name="formula_mfr_decoder",
                disable_cpu_arena=False,
                allow_coreml=False,
                allow_openvino=False,
                allow_mlx=False,
                allow_graph_opt=False,
            )
        sel_dev = "cuda" if enc_dev == "cuda" and dec_dev == "cuda" else "cpu"
        tokenizer = Tokenizer.from_file(str(tok_path))

        enc_outs = enc_session.get_outputs()
        enc_out_name = enc_outs[0].name if enc_outs else "last_hidden_state"
        gpu_dev_id = 0
        if sel_dev == "cuda":
            try:
                cuda_opts = enc_session.get_provider_options().get("CUDAExecutionProvider", {})
                gpu_dev_id = int(cuda_opts.get("device_id", 0))
            except Exception:  # noqa: BLE001
                gpu_dev_id = 0

        if pre_session is not None and stp_session is not None:
            pre_out_names = [out.name for out in pre_session.get_outputs()]
            stp_out_names = [out.name for out in stp_session.get_outputs()]
            stp_inputs = stp_session.get_inputs()
            dec_in_names = [inp.name for inp in stp_inputs]
            dec_out_names = pre_out_names
            n_layers = sum(1 for name in dec_in_names if name.endswith(".decoder.key"))
            n_heads = _DEFAULT_HEADS
            head_dim = _DEFAULT_HEAD_DIM
            enc_dim = _DEFAULT_ENC_DIM
            for inp in stp_inputs:
                if inp.name == "past_key_values.0.decoder.key" and len(inp.shape) == 4:
                    if isinstance(inp.shape[1], int) and inp.shape[1] > 0:
                        n_heads = inp.shape[1]
                    if isinstance(inp.shape[3], int) and inp.shape[3] > 0:
                        head_dim = inp.shape[3]
            step0_out_names = pre_out_names
            step0_past_names = [
                n.replace("present.", "past_key_values.") for n in step0_out_names[1:]
            ]
            stepn_out_names = stp_out_names
            stepn_past_names = [
                n.replace("present.", "past_key_values.") for n in stepn_out_names[1:]
            ]
            enc_past_names = [n for n in step0_past_names if ".encoder." in n]
            self._dec_prefill = pre_session
            self._dec_step = stp_session
            self._split_mode = True
            self._split_has_argmax = bool(pre_out_names and pre_out_names[0] == "next_tokens")
            self._has_branch = False
        else:
            dec_inputs = dec_session.get_inputs()
            dec_in_names = [inp.name for inp in dec_inputs]
            dec_out_names = [out.name for out in dec_session.get_outputs()]
            n_layers = sum(1 for name in dec_in_names if name.endswith(".decoder.key"))
            n_heads = _DEFAULT_HEADS
            head_dim = _DEFAULT_HEAD_DIM
            enc_dim = _DEFAULT_ENC_DIM
            for inp in dec_inputs:
                if inp.name == "past_key_values.0.decoder.key" and len(inp.shape) == 4:
                    if isinstance(inp.shape[1], int) and inp.shape[1] > 0:
                        n_heads = inp.shape[1]
                    if isinstance(inp.shape[3], int) and inp.shape[3] > 0:
                        head_dim = inp.shape[3]
                elif inp.name == "encoder_hidden_states" and len(inp.shape) == 3:
                    if isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                        enc_dim = inp.shape[2]
            step0_out_names = dec_out_names
            step0_past_names = [
                n.replace("present.", "past_key_values.") for n in step0_out_names[1:]
            ]
            stepn_out_names = [dec_out_names[0]] + [
                n for n in dec_out_names[1:] if ".decoder." in n
            ]
            stepn_past_names = [
                n.replace("present.", "past_key_values.") for n in stepn_out_names[1:]
            ]
            enc_past_names = [n for n in step0_past_names if ".encoder." in n]
            self._dec_prefill = None
            self._dec_step = None
            self._split_mode = False
            self._split_has_argmax = False
            self._has_branch = "use_cache_branch" in dec_in_names

        self._enc = enc_session
        self._enc_out_name = enc_out_name
        self._gpu_device_id = gpu_dev_id
        self._dec = dec_session
        self._tok = tokenizer
        self._ort = ort
        self._dec_in_names = dec_in_names
        self._dec_out_names = dec_out_names
        self._step0_out_names = step0_out_names
        self._step0_past_names = step0_past_names
        self._stepn_out_names = stepn_out_names
        self._stepn_past_names = stepn_past_names
        self._enc_past_names = enc_past_names
        self._n_layers = n_layers
        self._n_heads = n_heads
        self._head_dim = head_dim
        self._enc_dim = enc_dim
        self._ov_false = ort.OrtValue.ortvalue_from_numpy(np.array([False], dtype=bool))
        self._ov_true = ort.OrtValue.ortvalue_from_numpy(np.array([True], dtype=bool))
        self._ov_bos1 = ort.OrtValue.ortvalue_from_numpy(np.array([[self._bos_id]], dtype=np.int64))
        self._ov_empty_kv1 = ort.OrtValue.ortvalue_from_numpy(
            np.zeros((1, n_heads, 0, head_dim), dtype=np.float32)
        )
        self._ov_dummy_enc1 = ort.OrtValue.ortvalue_from_numpy(
            np.zeros((1, 1, enc_dim), dtype=np.float32)
        )
        self._device = sel_dev
        self._loaded = True
        logger.info(
            "Pix2TextMfrRecognizer ready (%s@%s, device=%s, layers=%d, split=%s)",
            self._model_id,
            (self._revision or "main")[:8],
            self._device,
            self._n_layers,
            self._split_mode,
        )

    def unload(self) -> None:
        """Release ONNX Runtime sessions and reclaim arena memory."""
        if not self._loaded:
            return
        self._enc = None
        self._dec = None
        self._dec_prefill = None
        self._dec_step = None
        self._split_mode = False
        self._tok = None
        self._ov_false = None
        self._ov_true = None
        self._ov_bos1 = None
        self._ov_empty_kv1 = None
        self._ov_dummy_enc1 = None
        self._loaded = False
        gc.collect()
        logger.info("Pix2TextMfrRecognizer unloaded (device=%s)", self._device)

    @staticmethod
    def preprocess(crop: Image.Image) -> np.ndarray:
        """Resize *crop* to 384x384 RGB and normalize to ``[-1, 1]`` NCHW float32."""
        from PIL import Image as PilImage

        im = crop if crop.mode == "RGB" else crop.convert("RGB")
        if im.size != (_IMAGE_SIZE, _IMAGE_SIZE):
            resample = getattr(PilImage, "Resampling", PilImage).BICUBIC
            im = im.resize((_IMAGE_SIZE, _IMAGE_SIZE), resample)
        u8 = np.asarray(im)
        out = np.empty((1, 3, _IMAGE_SIZE, _IMAGE_SIZE), dtype=np.float32)
        out[0, 0] = _MFR_NORM_LUT[u8[:, :, 0]]
        out[0, 1] = _MFR_NORM_LUT[u8[:, :, 1]]
        out[0, 2] = _MFR_NORM_LUT[u8[:, :, 2]]
        return out

    def _extract_next_tokens(self, out0_ov: Any) -> np.ndarray:
        arr: np.ndarray = out0_ov.numpy()
        if self._split_has_argmax:
            return arr[:, -1] if arr.ndim >= 2 else arr
        return np.asarray(arr[:, -1].argmax(axis=-1))

    def _should_defer_cpu_step_shrink(self, session: Any, *, period: int = 64) -> bool:
        """Amortize arena shrinkage every *period* decode steps across chunks."""
        if not hasattr(session, "defer_shrink"):
            return False
        lock = getattr(self, "_step_shrink_lock", None)
        if lock is None:
            return False
        with lock:
            count = getattr(self, "_cpu_step_calls_since_shrink", 0) + 1
            if count >= period:
                self._cpu_step_calls_since_shrink = 0
                return False
            self._cpu_step_calls_since_shrink = count
            return True

    def _finish_predictions(
        self, seqs: list[list[int]], hit_eos: list[bool], aborted_repeat: list[bool]
    ) -> list[MfrPrediction]:
        preds: list[MfrPrediction] = []
        for i in range(len(seqs)):
            raw_latex = self._tok.decode(seqs[i], skip_special_tokens=True).strip()
            preds.append(
                MfrPrediction(
                    latex=normalize_mfr_spacing(raw_latex),
                    raw_latex=raw_latex,
                    n_tokens=len(seqs[i]),
                    hit_eos=hit_eos[i],
                    aborted_repeat=aborted_repeat[i],
                )
            )
        return preds

    @local_cuda()
    def _decode_chunk_split_cuda(
        self,
        pixel_values: np.ndarray,
        bs: int,
        cap: int,
        *,
        defer_enc_shrink: bool,
    ) -> list[MfrPrediction]:
        """Zero-KV-PCIe CUDA ``IOBinding`` autoregressive decode using split prefill + step graphs.

        ``encoder_hidden_states`` and all 16 KV cache tensors stay resident in
        GPU VRAM from step 0 through EOS; only ``(bs, 1)`` int64 token IDs cross
        PCIe per step. Finished slots stay parked on EOS rather than bouncing KV
        caches to host RAM for slicing (on GPUs small-batch step decode is
        weight-bandwidth bound, so keeping the batch resident is faster and
        bit-identical per sequence).
        """
        from contextlib import nullcontext

        from bibr.utils.onnx_providers import defer_arena_shrink

        gpu_id = self._gpu_device_id
        enc_ctx = defer_arena_shrink(self._enc) if defer_enc_shrink else nullcontext()
        with enc_ctx:
            enc_io = self._enc.io_binding()
            enc_io.bind_cpu_input("pixel_values", np.ascontiguousarray(pixel_values))
            enc_io.bind_output(self._enc_out_name, device_type="cuda", device_id=gpu_id)
            self._enc.run_with_iobinding(enc_io)
            enc_gpu = enc_io.get_outputs()[0]

        bos_arr = np.full((bs, 1), self._bos_id, dtype=np.int64)
        pre_ctx = defer_arena_shrink(self._dec_prefill) if defer_enc_shrink else nullcontext()
        with pre_ctx:
            pre_io = self._dec_prefill.io_binding()
            pre_io.bind_cpu_input("input_ids", bos_arr)
            pre_io.bind_ortvalue_input("encoder_hidden_states", enc_gpu)
            pre_io.bind_output(self._step0_out_names[0], device_type="cpu")
            for name in self._step0_out_names[1:]:
                pre_io.bind_output(name, device_type="cuda", device_id=gpu_id)
            self._dec_prefill.run_with_iobinding(pre_io)
            outs = pre_io.get_outputs()

        nxts0 = self._extract_next_tokens(outs[0])
        seqs: list[list[int]] = [[] for _ in range(bs)]
        hit_eos = [False] * bs
        aborted_repeat = [False] * bs
        active_mask = [False] * bs
        n_active = 0
        for i in range(bs):
            tok_id = int(nxts0[i])
            if tok_id == self._eos_id:
                hit_eos[i] = True
            else:
                seqs[i].append(tok_id)
                active_mask[i] = True
                n_active += 1

        if n_active and cap > 1:
            past_gpu = dict(zip(self._step0_past_names, outs[1:], strict=True))
            inp_arr = np.full((bs, 1), self._eos_id, dtype=np.int64)
            step_out0 = self._stepn_out_names[0]
            step_out_kv = self._stepn_out_names[1:]
            step_past_names = self._stepn_past_names
            # Reuse a single IOBinding across all decode steps and bind the
            # static cross-attention encoder KV tensors and output targets once
            # up front (cuts CUDA decode step latency ~3x vs per-step binding).
            stp_io = self._dec_step.io_binding()
            for pn, ov in past_gpu.items():
                if pn not in step_past_names:
                    stp_io.bind_ortvalue_input(pn, ov)
            stp_io.bind_output(step_out0, device_type="cpu")
            dec_kv = [past_gpu[pn] for pn in step_past_names]

            # Under per-run shrinking sessions (kSameAsRequested CUDA arena),
            # amortize shrinkage every 128 decode steps across formulas so
            # growing-sequence KV blocks stay tightly bounded (~20 MB) without
            # paying a cudaFree stall on every 1ms decode step.
            has_defer = hasattr(self._dec_step, "defer_shrink")
            since_shrink = getattr(self, "_step_calls_since_shrink", 0)
            for _step in range(1, cap):
                for i in range(bs):
                    inp_arr[i, 0] = seqs[i][-1] if active_mask[i] else self._eos_id
                stp_io.bind_cpu_input("input_ids", inp_arr)
                for pn, ov in zip(step_past_names, dec_kv, strict=True):
                    stp_io.bind_ortvalue_input(pn, ov)
                # Rebind growing decoder KV outputs each step so ORT allocates
                # the new (seq_len + 1) shape instead of checking against the
                # previous step's cached output OrtValue shape.
                for name in step_out_kv:
                    stp_io.bind_output(name, device_type="cuda", device_id=gpu_id)
                if has_defer:
                    since_shrink += 1
                    if since_shrink >= 128:
                        since_shrink = 0
                        step_ctx = nullcontext()
                    else:
                        step_ctx = defer_arena_shrink(self._dec_step)
                else:
                    step_ctx = nullcontext()
                with step_ctx:
                    self._dec_step.run_with_iobinding(stp_io)
                outs = stp_io.get_outputs()
                nxts = self._extract_next_tokens(outs[0])
                n_active = 0
                for i in range(bs):
                    if not active_mask[i]:
                        continue
                    tok_id = int(nxts[i])
                    if tok_id == self._eos_id:
                        hit_eos[i] = True
                        active_mask[i] = False
                        continue
                    seqs[i].append(tok_id)
                    if _has_trailing_token_repeat(seqs[i]):
                        aborted_repeat[i] = True
                        active_mask[i] = False
                        continue
                    n_active += 1
                if not n_active:
                    break
                dec_kv = list(outs[1:])
            self._step_calls_since_shrink = since_shrink

        return self._finish_predictions(seqs, hit_eos, aborted_repeat)

    def _decode_chunk_split_cpu(
        self,
        pixel_values: np.ndarray,
        bs: int,
        cap: int,
        *,
        defer_enc_shrink: bool,
    ) -> list[MfrPrediction]:
        """CPU split prefill + 1-thread step decode with active-sequence compaction & in-graph ArgMax."""
        from contextlib import nullcontext

        from bibr.utils.onnx_providers import defer_arena_shrink

        ort = self._ort
        enc_ctx = defer_arena_shrink(self._enc) if defer_enc_shrink else nullcontext()
        with enc_ctx:
            enc_ov = self._enc.run_with_ort_values(
                None, {"pixel_values": ort.OrtValue.ortvalue_from_numpy(pixel_values)}
            )[0]

        bos_ov = (
            self._ov_bos1
            if bs == 1
            else ort.OrtValue.ortvalue_from_numpy(np.full((bs, 1), self._bos_id, dtype=np.int64))
        )
        pre_ctx = defer_arena_shrink(self._dec_prefill) if defer_enc_shrink else nullcontext()
        with pre_ctx:
            outs = self._dec_prefill.run_with_ort_values(
                self._step0_out_names, {"input_ids": bos_ov, "encoder_hidden_states": enc_ov}
            )

        nxts0 = self._extract_next_tokens(outs[0])
        seqs: list[list[int]] = [[] for _ in range(bs)]
        hit_eos = [False] * bs
        aborted_repeat = [False] * bs
        active: list[int] = []
        for i in range(bs):
            tok_id = int(nxts0[i])
            if tok_id == self._eos_id:
                hit_eos[i] = True
            else:
                seqs[i].append(tok_id)
                active.append(i)

        if active and cap > 1:
            past_all = dict(zip(self._step0_past_names, outs[1:], strict=True))
            if len(active) < bs:
                idx_arr = np.array(active, dtype=np.int64)
                past_all = {
                    pn: ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(v.numpy()[idx_arr]))
                    for pn, v in past_all.items()
                }
            step_feed: dict[str, Any] = dict(past_all)
            inp_arr = np.empty((len(active), 1), dtype=np.int64)
            step_feed["input_ids"] = ort.OrtValue.ortvalue_from_numpy(inp_arr)

            for _step in range(1, cap):
                for pos, orig_i in enumerate(active):
                    inp_arr[pos, 0] = seqs[orig_i][-1]
                # Amortize CPU arena shrinkage every 64 steps across chunks so
                # short formulas still shrink and KV blocks never stay pinned.
                step_ctx = (
                    defer_arena_shrink(self._dec_step)
                    if self._should_defer_cpu_step_shrink(self._dec_step, period=64)
                    else nullcontext()
                )
                with step_ctx:
                    outs = self._dec_step.run_with_ort_values(self._stepn_out_names, step_feed)
                nxts = self._extract_next_tokens(outs[0])
                still_pos: list[int] = []
                new_active: list[int] = []
                for pos, orig_i in enumerate(active):
                    tok_id = int(nxts[pos])
                    if tok_id == self._eos_id:
                        hit_eos[orig_i] = True
                        continue
                    seqs[orig_i].append(tok_id)
                    if _has_trailing_token_repeat(seqs[orig_i]):
                        aborted_repeat[orig_i] = True
                        continue
                    still_pos.append(pos)
                    new_active.append(orig_i)

                if not new_active:
                    break
                if len(new_active) == len(active):
                    for pn, val in zip(self._stepn_past_names, outs[1:], strict=True):
                        step_feed[pn] = val
                else:
                    idx_arr = np.array(still_pos, dtype=np.int64)
                    for pn, val in zip(self._stepn_past_names, outs[1:], strict=True):
                        step_feed[pn] = ort.OrtValue.ortvalue_from_numpy(
                            np.ascontiguousarray(val.numpy()[idx_arr])
                        )
                    for en in self._enc_past_names:
                        step_feed[en] = ort.OrtValue.ortvalue_from_numpy(
                            np.ascontiguousarray(step_feed[en].numpy()[idx_arr])
                        )
                    active = new_active
                    inp_arr = np.empty((len(active), 1), dtype=np.int64)
                    step_feed["input_ids"] = ort.OrtValue.ortvalue_from_numpy(inp_arr)

        return self._finish_predictions(seqs, hit_eos, aborted_repeat)

    def _decode_chunk(
        self,
        crops: Sequence[Image.Image],
        cap: int,
        *,
        defer_enc_shrink: bool = False,
    ) -> list[MfrPrediction]:
        """Run batched encoder + zero-copy ``OrtValue``/``IOBinding`` active-sequence decoder on *crops*."""
        from contextlib import nullcontext

        from bibr.utils.onnx_providers import defer_arena_shrink

        ort = self._ort
        bs = len(crops)
        if bs == 1:
            pixel_values = self.preprocess(crops[0])
        else:
            pixel_values = np.concatenate([self.preprocess(c) for c in crops], axis=0)

        if self._split_mode and self._dec_prefill is not None and self._dec_step is not None:
            if (
                self._device == "cuda"
                and hasattr(self._enc, "io_binding")
                and hasattr(self._dec_prefill, "io_binding")
                and hasattr(self._dec_step, "io_binding")
            ):
                return self._decode_chunk_split_cuda(
                    pixel_values, bs, cap, defer_enc_shrink=defer_enc_shrink
                )
            return self._decode_chunk_split_cpu(
                pixel_values, bs, cap, defer_enc_shrink=defer_enc_shrink
            )

        enc_ctx = defer_arena_shrink(self._enc) if defer_enc_shrink else nullcontext()
        with enc_ctx:
            enc_ov = self._enc.run_with_ort_values(
                None, {"pixel_values": ort.OrtValue.ortvalue_from_numpy(pixel_values)}
            )[0]

        if bs == 1:
            empty_kv = self._ov_empty_kv1
            bos_ov = self._ov_bos1
        else:
            empty_kv = ort.OrtValue.ortvalue_from_numpy(
                np.zeros((bs, self._n_heads, 0, self._head_dim), dtype=np.float32)
            )
            bos_ov = ort.OrtValue.ortvalue_from_numpy(
                np.full((bs, 1), self._bos_id, dtype=np.int64)
            )

        feed: dict[str, Any] = {
            "input_ids": bos_ov,
            "encoder_hidden_states": enc_ov,
        }
        if self._has_branch:
            feed["use_cache_branch"] = self._ov_false
        for layer in range(self._n_layers):
            feed[f"past_key_values.{layer}.decoder.key"] = empty_kv
            feed[f"past_key_values.{layer}.decoder.value"] = empty_kv
            feed[f"past_key_values.{layer}.encoder.key"] = empty_kv
            feed[f"past_key_values.{layer}.encoder.value"] = empty_kv

        seqs: list[list[int]] = [[] for _ in range(bs)]
        hit_eos = [False] * bs
        aborted_repeat = [False] * bs

        # Keep the decoder arena alive across all autoregressive steps (up to 512
        # micro-runs per formula); shrink once on the initial prefill of the final
        # chunk so peak cross-attention buffers are returned cleanly.
        dec_prefill_ctx = defer_arena_shrink(self._dec) if defer_enc_shrink else nullcontext()
        with dec_prefill_ctx:
            outs = self._dec.run_with_ort_values(self._step0_out_names, feed)
        logits0 = outs[0].numpy()
        nxts0 = logits0[:, -1].argmax(axis=-1)
        active: list[int] = []
        for i in range(bs):
            tok_id = int(nxts0[i])
            if tok_id == self._eos_id:
                hit_eos[i] = True
            else:
                seqs[i].append(tok_id)
                active.append(i)

        if active and cap > 1:
            past_all = dict(zip(self._step0_past_names, outs[1:], strict=True))
            if len(active) < bs:
                idx_arr = np.array(active, dtype=np.int64)
                past_all = {
                    pn: ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(v.numpy()[idx_arr]))
                    for pn, v in past_all.items()
                }
                if not self._has_branch:
                    enc_ov = ort.OrtValue.ortvalue_from_numpy(
                        np.ascontiguousarray(enc_ov.numpy()[idx_arr])
                    )

            step_out_names = self._stepn_out_names if self._has_branch else self._step0_out_names
            step_past_names = self._stepn_past_names if self._has_branch else self._step0_past_names

            cur_b = len(active)
            step_feed: dict[str, Any] = dict(past_all)
            if self._has_branch:
                step_feed["use_cache_branch"] = self._ov_true
                step_feed["encoder_hidden_states"] = (
                    self._ov_dummy_enc1
                    if cur_b == 1
                    else ort.OrtValue.ortvalue_from_numpy(
                        np.zeros((cur_b, 1, self._enc_dim), dtype=np.float32)
                    )
                )
            else:
                step_feed["encoder_hidden_states"] = enc_ov

            inp_arr = np.empty((cur_b, 1), dtype=np.int64)
            inp_ov = ort.OrtValue.ortvalue_from_numpy(inp_arr)
            step_feed["input_ids"] = inp_ov

            period = 128 if self._device == "cuda" else 64
            for _step in range(1, cap):
                for pos, orig_i in enumerate(active):
                    inp_arr[pos, 0] = seqs[orig_i][-1]
                step_ctx = (
                    defer_arena_shrink(self._dec)
                    if self._should_defer_cpu_step_shrink(self._dec, period=period)
                    else nullcontext()
                )
                with step_ctx:
                    outs = self._dec.run_with_ort_values(step_out_names, step_feed)
                nxts = outs[0].numpy()[:, -1].argmax(axis=-1)
                still_pos: list[int] = []
                new_active: list[int] = []
                for pos, orig_i in enumerate(active):
                    tok_id = int(nxts[pos])
                    if tok_id == self._eos_id:
                        hit_eos[orig_i] = True
                        continue
                    seqs[orig_i].append(tok_id)
                    if _has_trailing_token_repeat(seqs[orig_i]):
                        aborted_repeat[orig_i] = True
                        continue
                    still_pos.append(pos)
                    new_active.append(orig_i)

                if not new_active:
                    break
                if len(new_active) == len(active):
                    for pn, val in zip(step_past_names, outs[1:], strict=True):
                        step_feed[pn] = val
                else:
                    idx_arr = np.array(still_pos, dtype=np.int64)
                    for pn, val in zip(step_past_names, outs[1:], strict=True):
                        step_feed[pn] = ort.OrtValue.ortvalue_from_numpy(
                            np.ascontiguousarray(val.numpy()[idx_arr])
                        )
                    if self._has_branch:
                        for en in self._enc_past_names:
                            step_feed[en] = ort.OrtValue.ortvalue_from_numpy(
                                np.ascontiguousarray(step_feed[en].numpy()[idx_arr])
                            )
                        step_feed["encoder_hidden_states"] = (
                            self._ov_dummy_enc1
                            if len(new_active) == 1
                            else ort.OrtValue.ortvalue_from_numpy(
                                np.zeros((len(new_active), 1, self._enc_dim), dtype=np.float32)
                            )
                        )
                    else:
                        step_feed["encoder_hidden_states"] = ort.OrtValue.ortvalue_from_numpy(
                            np.ascontiguousarray(
                                step_feed["encoder_hidden_states"].numpy()[idx_arr]
                            )
                        )
                    active = new_active
                    inp_arr = np.empty((len(active), 1), dtype=np.int64)
                    inp_ov = ort.OrtValue.ortvalue_from_numpy(inp_arr)
                    step_feed["input_ids"] = inp_ov

        preds: list[MfrPrediction] = []
        for i in range(bs):
            raw_latex = self._tok.decode(seqs[i], skip_special_tokens=True).strip()
            preds.append(
                MfrPrediction(
                    latex=normalize_mfr_spacing(raw_latex),
                    raw_latex=raw_latex,
                    n_tokens=len(seqs[i]),
                    hit_eos=hit_eos[i],
                    aborted_repeat=aborted_repeat[i],
                )
            )
        return preds

    def recognize(self, crop: Image.Image, *, max_tokens: int | None = None) -> MfrPrediction:
        """Recognize a single cropped display formula image into LaTeX."""
        if not self._loaded or self._enc is None or self._dec is None or self._tok is None:
            raise RuntimeError("Pix2TextMfrRecognizer is not loaded")

        cap = max(1, int(max_tokens)) if max_tokens is not None else self._max_tokens
        return self._decode_chunk([crop], cap, defer_enc_shrink=False)[0]

    def recognize_batch(
        self,
        crops: Sequence[Image.Image],
        *,
        max_tokens: int | None = None,
    ) -> list[MfrPrediction]:
        """Recognize multiple display formula crops using batched + CPU data-parallel decoding.

        Sorts crops descending by area so large multi-line equations start first
        and batch with similar-sized formulas, then restores original order.
        Produces bit-identical predictions to calling :meth:`recognize` per crop.
        """
        if not self._loaded or self._enc is None or self._dec is None or self._tok is None:
            raise RuntimeError("Pix2TextMfrRecognizer is not loaded")
        n = len(crops)
        if n == 0:
            return []
        cap = max(1, int(max_tokens)) if max_tokens is not None else self._max_tokens
        if n == 1:
            return self._decode_chunk([crops[0]], cap, defer_enc_shrink=False)

        for crop in crops:
            if hasattr(crop, "load"):
                crop.load()

        order = sorted(range(n), key=lambda i: -(crops[i].size[0] * crops[i].size[1]))
        sorted_crops = [crops[i] for i in order]
        bs = _CUDA_BATCH_SIZE if self._device == "cuda" else _CPU_BATCH_SIZE
        chunks = [sorted_crops[start : start + bs] for start in range(0, n, bs)]

        flat: list[MfrPrediction] = []
        if self._device != "cuda" and len(chunks) > 1:
            from bibr.utils.onnx_providers import (
                cpu_data_parallel_workers,
                run_cpu_dp_bounded,
            )

            workers = min(len(chunks), cpu_data_parallel_workers(cap=6))
            if workers > 1:
                # Submit all chunks into the bounded sliding-window pool (so 5-8
                # formulas run in parallel instead of serially). Never defer
                # arena shrink on the heaviest chunk (idx 0) or the final
                # ``workers`` chunks so whichever worker finishes last reclaims
                # peak buffers cleanly without a tail wave barrier.
                tail_start = max(0, len(chunks) - workers)
                for part in run_cpu_dp_bounded(
                    list(enumerate(chunks)),
                    lambda item: self._decode_chunk(
                        item[1], cap, defer_enc_shrink=(item[0] != 0 and item[0] < tail_start)
                    ),
                    workers=workers,
                ):
                    flat.extend(part)
            else:
                for idx, ch in enumerate(chunks):
                    flat.extend(
                        self._decode_chunk(ch, cap, defer_enc_shrink=(idx < len(chunks) - 1))
                    )
        else:
            for idx, ch in enumerate(chunks):
                flat.extend(self._decode_chunk(ch, cap, defer_enc_shrink=(idx < len(chunks) - 1)))

        restored: list[MfrPrediction | None] = [None] * n
        for pos, orig_idx in enumerate(order):
            restored[orig_idx] = flat[pos]
        return [p for p in restored if p is not None]

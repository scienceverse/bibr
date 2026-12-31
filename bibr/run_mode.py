"""Resolve the LLM extraction policy and the independent PDF reader.

Schema 13 and the pipeline use "standard" for local metadata extraction and
"xl" for the LLM stages (also the legacy structure-only route). Only the
combination of OCR and an active LLM is presented to users as bibr XL.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, cast

from bibr.config import GlobalSettings, snapshot_settings
from bibr.exceptions import InputValidationError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bibr.pipeline.context import RunMode

logger = logging.getLogger(__name__)

#: What XL mode adds beyond standard mode, for one-line summaries (``bibr doctor``,
#: ``--dry-run``). It mirrors :func:`standard_settings`: standard mode runs local models alone.
STANDARD_SKIPS = "the LLM's check of uncertain titles, authors, sections and references"

# Reference-parse strategies that call an LLM. A per-run ``--refs`` or
# ``--ref-seg`` that names one is refused when standard mode was explicitly locked;
# only the setting is swapped here.
LLM_PARSE_STRATEGIES = frozenset({"llm", "llm-chunked", "ref-llm"})

# The LLM settings whose being set says the user chose an LLM.
_LLM_CHOICES = frozenset({"provider", "model", "base_url"})

# Backwards-compatible run-mode spellings accepted at every input boundary.
_MODE_ALIASES: dict[str, str] = {
    "lite": "standard",
    "fast": "standard",
    "full": "xl",
}


def normalize_mode(value: str | None) -> str | None:
    """Normalize a run-mode spelling (case-insensitive; ``lite``/``fast`` → ``standard``, ``full`` → ``xl``)."""
    if value is None:
        return None
    cleaned = value.strip().lower()
    return _MODE_ALIASES.get(cleaned, cleaned)


def llm_configured(settings: GlobalSettings, backend: str | None = None) -> bool:
    """Whether an LLM is set up to be called, judged from the settings alone.

    A managed local backend always counts. For the cloud backend, so does naming
    a provider, a model or an endpoint (``LLM_PROVIDER``, ``LLM_MODEL``,
    ``LLM_BASE_URL``, from the environment, a ``.env`` file or an assignment):
    whoever did meant to call an LLM, and a missing key or a mistyped key
    variable then stops an ``auto``/``xl`` run at the credential check, instead
    of quietly turning it into a standard one. Naming none of them leaves the
    default provider (Google), which is configured once its key is set
    (``LLM_API_KEY`` or ``GOOGLE_API_KEY``).

    This does not build a client. The credential check (``preflight_credentials``)
    also raises for a key that would cross the internet in clear text, and
    reading that as "no LLM" would quietly turn a broken configuration into a
    standard run under ``auto``. Here a half-set-up provider is configured, so
    an ``auto`` run resolves to ``xl`` and the same error stops it.

    ``backend`` is the run's ``--llm`` value; ``None`` uses ``LLM_BACKEND``.
    """
    if (backend or settings.llm.backend) != "cloud":
        return True
    llm = settings.llm
    # Not the whole set: ``rate_limit_rpm`` and others are filled in on their own.
    if llm.model_fields_set & _LLM_CHOICES:
        return True
    return bool(llm.api_key or settings.GOOGLE_API_KEY)


def resolve_mode(
    settings: GlobalSettings, explicit: str | None = None, backend: str | None = None
) -> RunMode:
    """The mode one run takes: ``explicit`` (the flag), then ``PIPELINE_MODE`` (default ``standard``).

    ``auto`` resolves to ``standard`` when :func:`llm_configured` is false and ``xl``
    when it is true. An explicit ``xl`` with no LLM is not changed here; the caller's
    credential check reports it and suggests running without ``--xl`` (or ``--standard``).
    """
    raw = explicit if explicit is not None else settings.pipeline.mode
    chosen = normalize_mode(raw)
    if chosen == "auto":
        return "xl" if llm_configured(settings, backend) else "standard"
    if chosen not in ("standard", "xl"):
        raise InputValidationError(f"Unknown run mode {raw!r}. Valid values: standard, xl, auto.")
    return cast("RunMode", chosen)


def resolve_run_mode(
    settings: GlobalSettings,
    *,
    explicit: str | None = None,
    llm_backend: str | bool | None = None,
    llm_flags: Sequence[str] = (),
    no_llm: bool = False,
    standard_label: str = "--standard",
) -> RunMode:
    """The mode a user-facing entry point (``bibr chew``, ``bibr batch``, ``bibr.chew``) takes.

    :func:`resolve_mode` plus the rules about what the user asked for:

    * ``no_llm`` is a structure-only run. It stays ``xl``: its LLM stages are
      skipped by ``no_llm`` itself, and it never takes the standard overlay.
    * An explicit LLM request overrides the saved preset, including the
      standard preset written by setup. Explicit standard on this call
      still refuses LLM options. Reference flags alone cannot override a
      saved standard lock.
    * ``llm_backend=False`` keeps full local extraction without LLM checks.
    """
    if no_llm:
        return "xl"
    norm_explicit = normalize_mode(explicit)
    if llm_backend is False:
        if llm_flags:
            raise ValueError(f"{', '.join(llm_flags)} requires an LLM but llm=False.")
        return "standard"
    if norm_explicit is None and llm_backend and llm_flags:
        return "xl"
    if llm_backend is True:
        llm_backend = None
    if norm_explicit == "auto":
        if llm_flags:
            return "xl"
        return resolve_mode(settings, "auto", backend=llm_backend)
    if norm_explicit is None and llm_flags:
        setting_mode = normalize_mode(settings.pipeline.mode)
        mode_explicitly_set = "mode" in settings.pipeline.model_fields_set
        if not mode_explicitly_set or setting_mode == "auto":
            return "xl"
    mode = resolve_mode(settings, norm_explicit, backend=llm_backend)
    if mode == "standard" and llm_flags:
        origin = (
            standard_label
            if norm_explicit == "standard"
            else f"PIPELINE_MODE={settings.pipeline.mode}"
        )
        raise ValueError(
            f"{', '.join(llm_flags)} calls an LLM, which standard mode ({origin}) never does. "
            "Run in XL mode (--xl) to use the LLM, or drop the option."
        )
    return mode


def resolve_ocr_request(
    settings: GlobalSettings,
    *,
    explicit: str | None,
    ocr: str | bool | None,
    url: str | None,
    model: str | None,
    profile: str | None,
    no_llm: bool,
    requested: bool | None = None,
    llm_requested: bool = False,
) -> tuple[str, bool]:
    """Return the PDF reader and whether the caller chose its route.

    Use the original preset, never the LLM policy inferred from --llm or
    --refs. An explicitly configured OCR route remains an independent opt-in.
    A named server outranks a configured cloud provider even with bare --ocr.
    """
    from bibr.ocr.registry import (
        TEXT_LAYER_BACKEND,
        ocr_route_chosen,
        requested_backend,
        resolve_url_backend,
        url_request,
    )

    if ocr is False or ocr == TEXT_LAYER_BACKEND:
        return TEXT_LAYER_BACKEND, requested is not False
    backend = requested_backend(ocr) if isinstance(ocr, str) else None
    configured = settings.ocr.backend if "backend" in settings.ocr.model_fields_set else None
    if requested is None:
        requested = ocr is True or ocr_route_chosen(
            settings, backend=backend, url=url, model=model, profile=profile
        )
    if url:
        return resolve_url_backend(url_request(backend, configured), url), requested
    if backend and requested:
        return backend, True
    if ocr is True or normalize_mode(explicit) == "xl":
        return (
            configured if configured and configured != TEXT_LAYER_BACKEND else "paddle"
        ), requested
    if requested or no_llm:
        return configured or "paddle", requested
    # Auto's historical all-or-nothing selection applies when the user
    # hasn't chosen the LLM independently. A saved XL preset opts into both.
    preset = normalize_mode(explicit or settings.pipeline.mode)
    if preset == "xl" or (preset == "auto" and not llm_requested and llm_configured(settings)):
        return "paddle", False
    return TEXT_LAYER_BACKEND, False


def describe_ref_strategies(seg: str, parse: str) -> str:
    """The two strategies of :func:`resolve_ref_strategies` in words, for people to read."""
    if parse == "off":
        return "not read (off)"
    own = "bibr's own model"
    if (seg, parse) == ("geom", "ner"):  # the default
        return f"{own}s"
    splitter = "the LLM" if seg == "llm" else own
    reader = {"ref-llm": "the reference LLM"}.get(parse, "the LLM")
    if parse not in LLM_PARSE_STRATEGIES:
        reader = own
    if splitter != reader:
        who = f"split by {splitter}, read by {reader}"
    else:
        who = f"{own}s" if reader == own else reader
    return f"{who} ({seg}, {parse})"


def resolve_ref_strategies(
    seg_override: str | None = None,
    parse_override: str | None = None,
    *,
    settings: GlobalSettings | None = None,
    llm_skipped: bool = False,
) -> tuple[str, str]:
    """Resolve effective ``(seg_strategy, parse_strategy)``.

    Per-run overrides (carried on ``RunConfig`` from ``chew(refs=...)`` / CLI
    ``--refs``/``--ref-seg``) win over every Settings knob, so callers never
    need to mutate the process-global ``Settings``.

    Below the overrides sit the decoupled Settings knobs
    (``REF_SEG_STRATEGY`` / ``REF_PARSE_STRATEGY``); an explicit ``None``
    means the built-in default — ``("geom", "ner")``, the local geometry
    segmenter + local ModernBERT-CRF parser. Set parse=llm (CLI ``--refs
    llm``) for full reference precision.

    Segmentation defaults to the local geometry GBM (``geom``), which cascades
    region anchors → LLM → CRF when geometry is absent or unconfident.
    ``REF_SEG_STRATEGY=region`` makes region anchors the primary tier (still
    falling back to LLM → CRF); ``REF_SEG_LLM_FALLBACK=false`` removes the LLM
    tier from the cascade entirely (region → CRF only). Force the LLM
    segmenter with ``REF_SEG_STRATEGY=llm``; the CRF segmenter is opt-in via
    ``=crf``.

    A run with no LLM (*llm_skipped*, standard mode) parses with the local parser
    whatever was asked; the entry points refuse an LLM parse flag there, so
    this only catches a setting or a direct caller.
    """
    effective = settings if settings is not None else snapshot_settings()
    seg = seg_override if seg_override is not None else effective.REF_SEG_STRATEGY
    parse = parse_override if parse_override is not None else effective.REF_PARSE_STRATEGY
    if seg is None:
        seg = "geom"
    if parse is None:
        parse = "ner"
    parse = parse.lower()
    if llm_skipped and parse not in ("ner", "off"):
        parse = "ner"
    return seg.lower(), parse


def standard_settings(settings: GlobalSettings | None = None) -> GlobalSettings:
    """A snapshot of ``settings`` with every LLM path turned off, for a standard run.

    The front-matter tagger answers alone (``front_tagger_mode="only"``), the
    section and paper classifiers keep their label instead of escalating (the
    section threshold then follows its no-escalation default of 0.5, unless set),
    and implicit-section detection, the reference segmenter and parser fallbacks,
    and the merged core-metadata call are off. The local rules that stand in for what
    an LLM would put right (front matter, statistic text, citation linking, funders,
    affiliation places, author roles) are on.
    A setting-level reference strategy that names the LLM becomes the local one.
    ``settings`` itself is not changed.
    """
    standard = snapshot_settings(settings)
    standard.ml.front_tagger_mode = "only"
    standard.ml.section_classifier_llm_escalation = False
    standard.ml.paper_classifier_llm_escalation = False
    standard.IMPLICIT_SECTION_DETECTION = False
    standard.FRONT_TAGGER_RULES = True
    # Standard mode has no LLM equation fallback, so deterministic glitch repair
    # is always on here. XL keeps EQUATION_REPAIR_GLITCHES=False by default (opt-in
    # via env/setting) so partial regex repairs cannot mark a sentence extracted and
    # skip the LLM fallback on dropped threshold comparators (e.g. "F 16.23, p .05").
    standard.EQUATION_REPAIR_GLITCHES = True
    standard.CITATION_RULE_TIER3 = True
    if "EXPORT_UNMATCHED_CITATIONS" not in standard.model_fields_set:
        standard.EXPORT_UNMATCHED_CITATIONS = True
    standard.FUNDING_RULES = True
    standard.AFFILIATION_RULES = True
    standard.CONTRIBUTION_RULES = True
    standard.REF_SEG_LLM_FALLBACK = False
    standard.REF_NER_LLM_FALLBACK = False
    standard.llm.merged_core_metadata = False
    if standard.REF_SEG_STRATEGY == "llm":
        _log_local_strategy("REF_SEG_STRATEGY", "llm", "geom")
        standard.REF_SEG_STRATEGY = "geom"
    if standard.REF_PARSE_STRATEGY in LLM_PARSE_STRATEGIES:
        _log_local_strategy("REF_PARSE_STRATEGY", standard.REF_PARSE_STRATEGY, "ner")
        standard.REF_PARSE_STRATEGY = "ner"
    return standard


def front_tagger_mode(
    settings: GlobalSettings, *, llm_backend: str = "cloud", no_llm: bool = False
) -> str:
    """``ML_FRONT_TAGGER_MODE`` of a run that is not standard, with ``auto`` decided.

    The tagger and bibr's own small LLMs were measured against each other: the tagger reads the
    title page better and faster, and no worse where it is in doubt, so it goes first and the LLM
    fills the gaps. Other LLMs are asked for everything.
    """
    mode = getattr(settings.ml, "front_tagger_mode", "off")
    if mode != "auto":
        return mode
    return "first" if not no_llm and _asks_bibrs_own_llm(settings, llm_backend) else "off"


def _asks_bibrs_own_llm(settings: GlobalSettings, llm_backend: str) -> bool:
    names = {
        "cloud": ["model"],
        "llmster": ["llmster_model"],
        "rapid-mlx": ["local_model", "rapid_mlx_model"],
    }.get(llm_backend)
    llm = getattr(settings, "llm", None)
    for name in names or ["local_model"]:
        if model := getattr(llm, name, None):
            return "bibr-extract" in model.lower()
    return names is None  # the other managed servers load one of bibr's own by default


def run_settings(
    settings: GlobalSettings, *, mode: str, llm_backend: str = "cloud", no_llm: bool = False
) -> GlobalSettings:
    """The settings of one run. ``settings`` itself is not changed.

    A standard run takes :func:`standard_settings`. Any other gets its front-matter tagger's
    mode decided (:func:`front_tagger_mode`), with the local rules on where the tagger is asked.
    """
    if mode == "standard" and not no_llm:
        return standard_settings(settings)
    tagger = front_tagger_mode(settings, llm_backend=llm_backend, no_llm=no_llm)
    rules = settings.FRONT_TAGGER_RULES or tagger != "off"
    if (tagger, rules) == (settings.ml.front_tagger_mode, settings.FRONT_TAGGER_RULES):
        return settings
    # The rest stays shared: the server of a local LLM writes its model and limits into
    # settings.llm and settings.pipeline when it starts, which is after this.
    run = settings.model_copy()
    run.ml = settings.ml.model_copy(update={"front_tagger_mode": tagger})
    run.FRONT_TAGGER_RULES = rules
    return run


@functools.cache
def _log_local_strategy(name: str, asked: str, used: str) -> None:
    # Once per process and value: the run makes the same swap every time.
    logger.info("Standard mode makes no LLM call, so %s=%s is run as %s", name, asked, used)

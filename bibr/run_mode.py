"""Standard and XL run modes: which one a run takes, and what standard mode configures.

Standard mode (the default) runs bibr's local models alone without calling an LLM
(the front-matter tagger reads the title, authors and abstract, and PDFs without an
explicit OCR route are read from their text layer); XL mode runs the pipeline with
the configured LLM and OCR backend. ``PIPELINE_MODE`` (``standard``, ``xl`` or
``auto``) and the ``--standard`` / ``--xl`` flags choose. Legacy spellings ``lite``
and ``fast`` are accepted as aliases for ``standard``, and ``full`` for ``xl``.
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
    llm_backend: str | None = None,
    llm_flags: Sequence[str] = (),
    no_llm: bool = False,
    standard_label: str = "--standard",
) -> RunMode:
    """The mode a user-facing entry point (``bibr chew``, ``bibr batch``, ``bibr.chew``) takes.

    :func:`resolve_mode` plus the rules about what the user asked for:

    * ``no_llm`` is a structure-only run. It stays ``xl``: its LLM stages are
      skipped by ``no_llm`` itself, and it never takes the standard overlay.
    * ``llm_flags`` names the options given that only make sense with an LLM
      (``--llm``, ``--refs llm``, ``--ref-seg llm``). When ``PIPELINE_MODE`` was
      not explicitly locked to ``standard`` (unset default, or ``auto``), they
      opt the run into ``xl`` so the credential check reports any missing key.
      When standard mode was requested explicitly (``--standard`` or
      ``PIPELINE_MODE=standard``), they are refused: they would make the call
      the mode promises not to make. ``standard_label`` names how standard mode
      was chosen when it was explicit.
    """
    if no_llm:
        return "xl"
    norm_explicit = normalize_mode(explicit)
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


def standard_settings(settings: GlobalSettings) -> GlobalSettings:
    """A snapshot of ``settings`` with every LLM path turned off, for a standard run.

    The front-matter tagger answers alone (``front_tagger_mode="only"``), the
    section and paper classifiers keep their label instead of escalating (the
    section threshold then follows its no-escalation default of 0.5, unless set),
    and implicit-section detection, the reference segmenter and parser fallbacks,
    and the merged core-metadata call are off. The local rules that stand in for what
    an LLM would put right (front matter, statistic text, citation linking, funders,
    affiliation places) are on.
    A setting-level reference strategy that names the LLM becomes the local one.
    ``settings`` itself is not changed.
    """
    standard = snapshot_settings(settings)
    standard.ml.front_tagger_mode = "only"
    standard.ml.section_classifier_llm_escalation = False
    standard.ml.paper_classifier_llm_escalation = False
    standard.IMPLICIT_SECTION_DETECTION = False
    standard.FRONT_TAGGER_RULES = True
    standard.EQUATION_REPAIR_GLITCHES = True
    standard.CITATION_RULE_TIER3 = True
    standard.FUNDING_RULES = True
    standard.AFFILIATION_RULES = True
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


@functools.cache
def _log_local_strategy(name: str, asked: str, used: str) -> None:
    # Once per process and value: the run makes the same swap every time.
    logger.info("Standard mode makes no LLM call, so %s=%s is run as %s", name, asked, used)

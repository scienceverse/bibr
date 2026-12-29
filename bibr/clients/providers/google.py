"""Google provider adapter."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

import instructor

from bibr.clients.providers import register
from bibr.clients.providers.base import sdk_timeout_seconds
from bibr.clients.sdk_extras import missing_llm_sdk
from bibr.config import snapshot_settings
from bibr.utils.hosts import refuse_plaintext_llm_key

if TYPE_CHECKING:
    from bibr.config import GlobalSettings

logger = logging.getLogger(__name__)

# Gemini constrains ``thinkingConfig.thinkingBudget`` per model, and an illegal
# value is a hard 400 INVALID_ARGUMENT — which fails *every* LLM call in the
# pipeline, not just the one. Two constraints exist, and a blanket 0 violates
# the first:
#
#   * Newer models cannot disable thinking at all. This includes
#     ``gemini-3.5-flash-lite``, which is bibr's own default model, so the
#     stock google configuration was dead on arrival until this was resolved.
#   * Some models publish a minimum well above 1 — ``gemini-2.5-flash-lite``
#     rejects everything below 512, so clamping the first case up to 1
#     globally would break the second.
#
# Prefixes, so pinned point releases (``…-001``) inherit their family's rules.
# Verified against the live API 2026-07-25.
# Newer Gemini generations (Gemini 4 element models such as ``gemini-helium``
# and ``gemini-3.7-flash``/``gemini-3.8-flash``) configure reasoning via
# ``thinkingConfig.thinkingLevel`` instead of the legacy ``thinkingBudget``.
_THINKING_LEVEL_MINIMAL_PREFIXES: tuple[str, ...] = ("gemini-helium",)
_THINKING_LEVEL_LOW_PREFIXES: tuple[str, ...] = (
    "gemini-hydrogen",
    "gemini-neon",
    "gemini-carbon",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-4",
)
_NO_THINKING_DISABLE: tuple[str, ...] = (
    "gemini-2.5-pro",
    "gemini-3-pro",
    "gemini-3.1-pro",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
)
_MIN_THINKING_BUDGET: dict[str, int] = {
    "gemini-2.5-flash-lite": 512,
    "gemini-2.5-pro": 128,
}


def _uses_thinking_level(model: str) -> bool:
    m = (model or "").strip().lower()
    return m.startswith(_THINKING_LEVEL_MINIMAL_PREFIXES) or m.startswith(
        _THINKING_LEVEL_LOW_PREFIXES
    )


def _resolve_thinking_config(model: str, budget: int) -> dict[str, int | str] | None:
    """Build the ``thinking_config`` payload appropriate for *model* and *budget*.

    Gemini 4 / element-codenamed models (``gemini-helium`` etc.) and 3.7+/3.8+
    models use ``thinking_level``; earlier Gemini 2.5/3.x models use
    ``thinking_budget``.
    """
    m = (model or "").strip().lower()
    if _uses_thinking_level(m):
        if budget < 0:
            return None
        if budget == 0:
            level = "MINIMAL" if m.startswith(_THINKING_LEVEL_MINIMAL_PREFIXES) else "LOW"
            return {"thinking_level": level}
        if budget <= 1024:
            return {"thinking_level": "LOW"}
        if budget <= 8192:
            return {"thinking_level": "MEDIUM"}
        return {"thinking_level": "HIGH"}
    return {"thinking_budget": _resolve_thinking_budget(model, budget)}


def _resolve_thinking_budget(model: str, budget: int) -> int:
    """Map a configured ``budget`` onto a value ``model`` will actually accept.

    A negative budget means "let the model decide" (dynamic thinking) and is
    passed through as ``-1``; every Gemini model accepts it. Zero means
    "disabled" and is honoured wherever the model supports it, falling back to
    the cheapest legal budget where it does not. Positive budgets are raised to
    the model's published minimum rather than sent through to a 400.
    """
    model = (model or "").strip()
    if budget < 0:
        return -1
    minimum = next(
        (v for k, v in _MIN_THINKING_BUDGET.items() if model.startswith(k)),
        0,
    )
    if budget == 0:
        # "Disabled" must stay disabled wherever the model allows it — the
        # minimum applies to real thinking budgets, not to the off switch.
        if not any(model.startswith(p) for p in _NO_THINKING_DISABLE):
            return 0
        resolved = max(1, minimum)
        logger.debug(
            "%s cannot disable thinking — using the minimum budget %d instead of 0",
            model,
            resolved,
        )
        return resolved
    return max(budget, minimum)


@register
class GoogleProvider:
    name: ClassVar[str] = "google"

    def __init__(self, settings: GlobalSettings | None = None) -> None:
        self._settings = settings if settings is not None else snapshot_settings()

    def build_client(self) -> instructor.AsyncInstructor:
        api_key = self._settings.llm.api_key or self._settings.GOOGLE_API_KEY
        if not api_key:
            raise ValueError(
                "Google API key required. Set LLM_API_KEY or GOOGLE_API_KEY environment variable."
            )
        refuse_plaintext_llm_key(
            None,
            api_key,
            allow_insecure_http=self._settings.llm.allow_insecure_http,
            provider=self.name,
        )
        missing = missing_llm_sdk(self.name)
        if missing:
            # The SDKs are the ``google`` extra: say so before Instructor's own
            # ImportError, which names neither the extra nor the setting.
            raise ValueError(missing)
        model_string = f"google/{self._settings.llm.model}"
        # google-genai does not retry unless asked to, but sets no request
        # timeout either; its timeout is in milliseconds.
        return instructor.from_provider(
            model_string,
            async_client=True,
            api_key=api_key,
            http_options={"timeout": int(sdk_timeout_seconds(self._settings) * 1000)},
        )

    def call_kwargs(self, reasoning_effort: str | None, max_tokens: int | None = None) -> dict:  # noqa: ARG002
        # gemini-3 family models default to thinking-on, which causes the
        # model to emit a reasoning trace alongside the structured tool call.
        # Instructor sees the trace + the tool call as multiple function
        # calls and rejects with AssertionError. Always pass an explicit
        # thinking_config (default 0 = disabled) so behavior is deterministic
        # across model versions; raise budget via Settings.llm.thinking_budget
        # when reasoning is genuinely wanted, or set it negative for dynamic
        # thinking. The request is resolved against the model's own limits —
        # see _resolve_thinking_budget.
        thinking_config = _resolve_thinking_config(
            self._settings.llm.model, self._settings.llm.thinking_budget
        )
        kwargs: dict = {
            "generation_config": {
                # Deterministic extraction: temperature 0 (matches the OpenAI
                # adapter). Title/author/DOI/reference extraction must not vary
                # run-to-run; sampling at temp 1.0 was an accuracy/consistency leak.
                "temperature": 0.0,
                "max_tokens": max_tokens or self._settings.llm.max_tokens,
            },
        }
        if thinking_config is not None:
            kwargs["thinking_config"] = thinking_config
        return kwargs

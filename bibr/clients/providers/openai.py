"""OpenAI provider adapter."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, ClassVar

import instructor

from bibr.clients.providers import register
from bibr.clients.providers.base import bound_sdk_client
from bibr.config import snapshot_settings
from bibr.utils.hosts import refuse_plaintext_llm_key

if TYPE_CHECKING:
    from bibr.config import GlobalSettings

# ``LLM_INSTRUCTOR_MODE`` value -> instructor mode for custom-base_url servers.
_MODE_ALIASES = {
    "json": instructor.Mode.JSON,
    "md_json": instructor.Mode.MD_JSON,
    "markdown_json": instructor.Mode.MD_JSON,
    "json_schema": instructor.Mode.JSON_SCHEMA,
    "tools": instructor.Mode.TOOLS,
}


_OPENAI_REASONING_PREFIXES: tuple[str, ...] = ("o1", "o3", "o4", "gpt-5", "gpt-6")
# Models whose lowest reasoning effort is ``none`` rather than ``minimal``.
_OPENAI_NONE_EFFORT_PREFIXES: tuple[str, ...] = ("gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-6")


def _normalize_openai_model(model: str) -> str:
    m = (model or "").strip().lower()
    if m.startswith("openai/"):
        m = m[len("openai/") :]
    return m


def _resolve_reasoning_effort(model: str, effort: str | None) -> str | None:
    """Map legacy ``minimal`` onto ``none`` for GPT-6 / GPT-5.1+ models."""
    if not effort:
        return effort
    m = _normalize_openai_model(model)
    if effort.strip().lower() == "minimal" and m.startswith(_OPENAI_NONE_EFFORT_PREFIXES):
        return "none"
    return effort


def _rejects_temperature(model: str, effort: str | None) -> bool:
    """Whether a real OpenAI model rejects explicit ``temperature`` values.

    OpenAI's reasoning families (``o1``, ``o3``, ``o4``, ``gpt-5``, ``gpt-6``)
    answer ``temperature=0.0`` with HTTP 400 when reasoning is enabled.
    Non-reasoning ``gpt-5-chat*`` aliases still accept ``temperature``, as do
    ``gpt-5.1``/``gpt-5.2``/``gpt-5.4``/``gpt-6`` when reasoning is disabled
    (``none``).
    """
    m = _normalize_openai_model(model)
    if not m or m.startswith("gpt-5-chat"):
        return False
    is_reasoning = any(
        m == prefix or m.startswith(f"{prefix}-") or m.startswith(f"{prefix}.")
        for prefix in _OPENAI_REASONING_PREFIXES
    )
    if not is_reasoning:
        return False
    resolved = _resolve_reasoning_effort(m, effort)
    return not (
        m.startswith(_OPENAI_NONE_EFFORT_PREFIXES) and (resolved or "").strip().lower() == "none"
    )


def _resolve_instructor_mode(raw: str) -> instructor.Mode:
    """Resolve ``LLM_INSTRUCTOR_MODE`` to an instructor mode.

    Default (empty / unknown) is JSON_SCHEMA — strict guided decoding, the
    safe choice for capable models. ``json`` (json_object) trades strictness
    for prompt-driven field population, which small local models need to
    avoid skipping optional fields under a strict grammar.
    """
    return _MODE_ALIASES.get(raw.strip().lower(), instructor.Mode.JSON_SCHEMA)


@register
class OpenAIProvider:
    name: ClassVar[str] = "openai"

    def __init__(self, settings: GlobalSettings | None = None) -> None:
        self._settings = settings if settings is not None else snapshot_settings()

    def build_client(
        self, mode_override: instructor.Mode | None = None
    ) -> instructor.AsyncInstructor:
        api_key = self._settings.llm.api_key
        if not api_key and not self._settings.llm.base_url:
            raise ValueError("OpenAI API key required. Set LLM_API_KEY environment variable.")
        refuse_plaintext_llm_key(
            self._settings.llm.base_url,
            api_key,
            allow_insecure_http=self._settings.llm.allow_insecure_http,
            provider=self.name,
        )
        kwargs: dict = {"async_client": True, "api_key": api_key or "not-needed"}
        if self._settings.llm.base_url:
            kwargs["base_url"] = self._settings.llm.base_url
            # A custom base_url means a local/self-hosted OpenAI-compatible
            # server (LM Studio, vLLM, llama.cpp, …). Those commonly reject
            # instructor's default TOOLS mode (object-form ``tool_choice``)
            # but accept JSON_SCHEMA structured outputs. Real OpenAI keeps the
            # default TOOLS mode. ``LLM_INSTRUCTOR_MODE`` overrides (e.g. "json"
            # for small models that skip optional fields under strict grammar).
            # ``mode_override`` (set for the empty-author re-roll) forces a
            # specific mode regardless of the configured default — free-JSON
            # mode drops the strict grammar's []-is-minimal-valid escape.
            kwargs["mode"] = (
                mode_override
                if mode_override is not None
                else _resolve_instructor_mode(self._settings.llm.instructor_mode)
            )
        client: instructor.AsyncInstructor = instructor.from_provider(
            f"openai/{self._settings.llm.model}", **kwargs
        )
        return bound_sdk_client(client, self._settings)

    def call_kwargs(self, reasoning_effort: str | None, max_tokens: int | None = None) -> dict:
        raw_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else self._settings.llm.reasoning_effort
        )
        effort = (
            raw_effort
            if self._settings.llm.base_url
            else _resolve_reasoning_effort(self._settings.llm.model, raw_effort)
        )
        kwargs: dict = {}
        if self._settings.llm.base_url or not _rejects_temperature(
            self._settings.llm.model, effort
        ):
            kwargs["temperature"] = self._settings.llm.temperature
        if self._settings.llm.base_url and self._settings.llm.chat_template_kwargs:
            kwargs["extra_body"] = {
                "chat_template_kwargs": copy.deepcopy(self._settings.llm.chat_template_kwargs)
            }
        # Self-hosted OpenAI-compatible servers (vLLM/SGLang/vllm-mlx via
        # LLM_BASE_URL) reject caps above their (to us, unknown) max_model_len
        # on tight-context servers. Omit only the implicit global default so
        # the server can auto-fit generation to max_model_len - prompt_len.
        # Explicit task-level caps are intentional runaway guards and must win.
        omit_cap = (
            self._settings.llm.base_url
            and "max_tokens" not in self._settings.llm.model_fields_set
            and max_tokens is None
        )
        if not omit_cap:
            cap = max_tokens or self._settings.llm.max_tokens
            if self._settings.llm.base_url:
                # OpenAI-compatible local runtimes generally implement the
                # older chat-completions field. vllm-mlx 0.4 ignores
                # max_completion_tokens entirely and falls back to its 32k
                # default, which can stall local batched inference.
                kwargs["max_tokens"] = cap
            else:
                kwargs["max_completion_tokens"] = cap
        if effort:
            kwargs["reasoning_effort"] = effort
        return kwargs

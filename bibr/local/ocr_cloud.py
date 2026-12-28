"""Cloud vision-LLM OCR backends (Gemini, OpenAI, Anthropic).

Each provider is registered as a separate OCR backend via the standard
``bibr.ocr.registry``. The underlying ``CloudOcrClient`` uses Instructor's
``from_provider()`` with multimodal image support to transcribe cropped
document regions into text, HTML tables, or LaTeX formulas.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import time
from typing import TYPE_CHECKING, Any, ClassVar, TypedDict, Unpack

from pydantic import BaseModel

from bibr.config import GlobalSettings, snapshot_settings
from bibr.ocr.profiles import cloud_vision_model
from bibr.ocr.registry import register

if TYPE_CHECKING:
    from bibr.exceptions import UpstreamServiceError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Vision prompts — richer instructions than GLM-OCR's terse task tags
# ---------------------------------------------------------------------------

_VISION_PROMPTS = {
    "text": (
        "Transcribe all text from this image region verbatim. Preserve line breaks "
        "exactly as they appear. Return only the transcribed text — no commentary, "
        "no markdown code fences, no explanations."
    ),
    "table": (
        "Transcribe this table as valid HTML using <table>, <tr>, <td>, <th> tags. "
        "Preserve cell contents, row/column structure, and any merged cells "
        "(rowspan/colspan). Return only the HTML — no commentary, no markdown code fences."
    ),
    "formula": (
        "Transcribe this mathematical formula as LaTeX. Return only the LaTeX source "
        "— no $$ delimiters, no commentary, no markdown code fences."
    ),
}

_PROMPT_MAP = {
    "Text Recognition:": "text",
    "Table Recognition:": "table",
    "Formula Recognition:": "formula",
}


class OcrResult(BaseModel):
    """Thin wrapper for structured output from the vision LLM."""

    text: str


# ---------------------------------------------------------------------------
# API key resolution per provider
# ---------------------------------------------------------------------------

# Placeholder API keys the managed local LLM backends write into
# settings.llm.api_key ("not-needed": llm/rapid_mlx, and llama_cpp/vllm_llm
# on a server bibr did not start; "lm-studio": llmster). They authenticate
# nothing — never forward one as a cloud vision credential. The per-launch key
# llama_cpp/vllm_llm write for their own server is never forwarded either:
# they also set llm.base_url to that server.
_MANAGED_LOCAL_PLACEHOLDER_KEYS = frozenset({"not-needed", "lm-studio"})


def _api_key_for_provider(
    provider: str,
    settings: GlobalSettings,
    *,
    vision_base_url: str | None = None,
) -> str | None:
    """Credential for a vision provider, without cross-provider contamination.

    ``settings.llm.api_key`` is used only when it is a real key for the SAME
    cloud provider that serves both the LLM and vision calls (e.g. LLM on
    Gemini + OCR on Gemini) *and* the LLM calls go to that provider's own
    endpoint: a set ``llm.base_url`` may point at another endpoint (a fleet
    proxy, OpenRouter, DeepSeek) whose key must never be sent to the vision
    provider. A managed-local placeholder, or a key belonging to a different
    provider (LLM on OpenAI + OCR on Gemini), falls through to the vision
    provider's own key — a cross-provider key is always a 401, and a
    placeholder is never a credential.
    """
    vision = _PROVIDER_STRINGS.get(provider, provider)
    llm_key = settings.llm.api_key
    if llm_key in _MANAGED_LOCAL_PLACEHOLDER_KEYS:
        llm_key = None
    if llm_key:
        llm_provider = _PROVIDER_STRINGS.get(settings.llm.provider, settings.llm.provider)
        llm_base_url = getattr(settings.llm, "base_url", None)
        resolved_vision_base_url = (
            vision_base_url
            if vision_base_url is not None
            else getattr(settings.ocr_vision, "base_url", None)
        )
        if llm_provider == vision and (
            not llm_base_url or llm_base_url == resolved_vision_base_url
        ):
            return llm_key
    if vision == "google":
        return settings.GOOGLE_API_KEY
    if vision == "anthropic":
        return settings.ANTHROPIC_API_KEY
    # OpenAI: leave unset so the Instructor SDK falls back to OPENAI_API_KEY.
    return None


_PROVIDER_STRINGS = {
    "gemini": "google",
    "google": "google",
    "openai": "openai",
    "anthropic": "anthropic",
}

# The key an SDK takes from the environment when it is passed none, where bibr's
# settings do not read that variable themselves.
_SDK_KEY_ENV = {"openai": "OPENAI_API_KEY", "google": "GEMINI_API_KEY"}


class CloudOcrRegionError(Exception):
    """The cloud model did not read one region, and its retries are spent.

    Not a :class:`bibr.exceptions.BibrError` and with no chained cause: the OCR
    stage ships the region blank and records ``OCR_REGION_FAILED`` in the
    export, as it does for a region an OCR server failed on, and the file goes
    on. The message is safe to export (no endpoint, no credential); the log
    keeps the provider's own error.
    """


class CloudOcrClient:
    """OCR backend that delegates to a cloud vision LLM via Instructor.

    Satisfies the ``OcrBackend`` protocol. Sends cropped region images
    through ``instructor.from_provider()`` with ``Image.from_raw_base64()``.
    """

    name: ClassVar[str] = "cloud"  # overridden by factory subclasses

    _MAX_RETRIES: ClassVar[int] = 3
    _RETRY_BASE_DELAY: ClassVar[float] = 1.0
    _RETRY_MAX_DELAY: ClassVar[float] = 8.0
    _RETRYABLE_STATUS: ClassVar[set[int]] = {429, 500, 502, 503, 504}
    # Systemic config/auth failures — every region will fail the same way.
    # Raise instead of degrading silently to blank content.
    _FATAL_STATUS: ClassVar[set[int]] = {401, 403, 404}
    # A provider that keeps answering 429 after every retry has usually run out
    # of quota (a free-tier key's daily limit), not hit a burst. Each region
    # would still spend its retries and limiter slots before shipping blank, so
    # a long paper ground on for an hour. After this many regions in a row end
    # rate-limited, fail the file with a clear error instead, and fail further
    # regions at once for _RATE_LIMIT_COOLDOWN_S so the other pages stop too.
    _RATE_LIMIT_TRIP_REGIONS: ClassVar[int] = 5
    _RATE_LIMIT_COOLDOWN_S: ClassVar[float] = 120.0
    # A vision model now and then loops on a region until it reaches its output
    # cap: Claude Haiku answered a one-line footer (708x28 px) with 16,384
    # tokens in 43 s, all discarded. A region cannot hold more text than its
    # pixels show, so Anthropic regions ask for one output token per 32 crop
    # pixels at 200 DPI (scaled with LAYOUT_DPI), at least 2,048, at most
    # OCR_VISION_MAX_TOKENS. On 252 papers the largest real answers were 1,455
    # tokens for text, 5,734 for a table, and text and tables carried at most
    # 0.013 characters per crop pixel at 200 DPI. These calls make no thinking
    # tokens: Instructor's default Anthropic mode forces the tool call, which
    # turns thinking off. Gemini and the OpenAI backend keep the full cap:
    # Gemini's thinking tokens and the reasoning tokens of reasoning models
    # behind an OpenAI-compatible API count against the same limit.
    _REGION_PIXELS_PER_TOKEN: ClassVar[int] = 32
    _REGION_MIN_TOKENS: ClassVar[int] = 2048

    def __init__(
        self,
        provider: str = "google",
        settings: GlobalSettings | None = None,
        model: str | None = None,
        base_url: str | None = None,
        **_kw: object,
    ):
        from bibr.clients.sdk_extras import missing_ocr_sdk

        missing = missing_ocr_sdk(provider)
        if missing:
            # At startup, not on the first region: the SDK is an optional extra.
            raise ValueError(missing)
        self._settings = settings if settings is not None else snapshot_settings()
        self._provider = provider
        self._model = model.strip() if isinstance(model, str) and model.strip() else None
        self._base_url = (
            base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
        )
        self._client = None  # lazy-init
        self._init_lock = asyncio.Lock()
        self._loaded = True
        self._rate_limited_regions = 0
        self._rate_limited_until = 0.0

        from bibr.utils.circuit_breaker import AsyncCircuitBreaker
        from bibr.utils.rate_limiter import AsyncLocalRateLimiter

        cfg = self._settings.ocr_vision
        interval = 60.0 / cfg.rate_limit_rpm

        self._rate_limiter = AsyncLocalRateLimiter(
            resource_id="ocr_vision",
            max_requests=1,
            window_seconds=interval,
        )
        self._breaker = AsyncCircuitBreaker(
            failure_threshold=self._settings.cb.failure_threshold,
            reset_timeout=self._settings.cb.reset_timeout_seconds,
            name="ocr_vision",
        )
        logger.info("CloudOcrClient ready (provider=%s)", provider)

    @property
    def _effective_settings(self) -> GlobalSettings:
        settings: GlobalSettings | None = getattr(self, "_settings", None)
        return settings if settings is not None else snapshot_settings()

    def _effective_model(self, settings: GlobalSettings | None = None) -> str:
        explicit = getattr(self, "_model", None)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        eff_settings = settings if settings is not None else self._effective_settings
        return cloud_vision_model(self._provider, eff_settings)

    def _effective_base_url(self, settings: GlobalSettings | None = None) -> str | None:
        explicit = getattr(self, "_base_url", None)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        eff_settings = settings if settings is not None else self._effective_settings
        base_url: str | None = getattr(eff_settings.ocr_vision, "base_url", None)
        return base_url

    async def _aget_client(self):
        """Lazily create the async Instructor client (race-safe)."""
        if self._client is not None:
            return self._client
        async with self._init_lock:
            if self._client is not None:
                return self._client
            import instructor

            settings = self._effective_settings
            instructor_provider = _PROVIDER_STRINGS.get(self._provider, self._provider)
            model_string = f"{instructor_provider}/{self._effective_model(settings)}"
            base_url = self._effective_base_url(settings)

            kwargs: dict[str, Any] = {"async_client": True}
            api_key = _api_key_for_provider(self._provider, settings, vision_base_url=base_url)
            if api_key is not None:
                kwargs["api_key"] = api_key
            from bibr.utils.hosts import refuse_plaintext_llm_key

            # The vision endpoint gets the LLM provider's key, so the LLM
            # opt-out governs it (OCR_ALLOW_INSECURE_HTTP, on by default in
            # docker-compose, is for the OCR server's own token). With no
            # key passed, the SDK sends the one in the environment instead.
            refuse_plaintext_llm_key(
                base_url,
                api_key or os.environ.get(_SDK_KEY_ENV.get(instructor_provider, "")),
                allow_insecure_http=settings.llm.allow_insecure_http,
                provider=instructor_provider,
            )
            if base_url:
                kwargs["base_url"] = base_url

            self._client = instructor.from_provider(model_string, **kwargs)
        return self._client

    @property
    def loaded(self) -> bool:
        return self._loaded

    def _max_tokens_for(self, image: Any) -> int:
        """Output cap for one region crop (see ``_REGION_PIXELS_PER_TOKEN``)."""
        settings = self._effective_settings
        cap = settings.ocr_vision.max_tokens
        size = getattr(image, "size", None)  # recognize also takes bytes and paths
        if self._provider != "anthropic" or not (isinstance(size, tuple) and len(size) == 2):
            return cap
        # Fewer pixels show the same text at a lower DPI.
        pixels_per_token = self._REGION_PIXELS_PER_TOKEN * (settings.layout.dpi / 200) ** 2
        budget: int = math.ceil(size[0] * size[1] / pixels_per_token)
        return min(cap, max(self._REGION_MIN_TOKENS, budget))

    def _resolve_prompt(self, glm_prompt: str) -> str:
        """Map a GLM-OCR task prompt to a verbose vision-LLM prompt."""
        key = _PROMPT_MAP.get(glm_prompt, "text")
        return _VISION_PROMPTS[key]

    async def recognize(self, image: Any, prompt: str) -> str:
        """OCR a single cropped region image via the cloud vision LLM.

        Args:
            image: PIL Image of the cropped region.
            prompt: GLM-OCR task prompt (e.g. "Text Recognition:").

        Returns:
            Recognized text (``""`` when the model read nothing in the region).

        Raises:
            CloudOcrRegionError: the call failed and is not retried further
                (retries spent, an answer cut off at its cap, a request the
                provider turned down). The stage ships the region blank with
                an ``OCR_REGION_FAILED`` warning.
            UpstreamServiceError: a failure every region would share (bad
                key or model, quota used up), which fails the file.
        """
        from instructor.processing.multimodal import Image as InstructorImage

        from bibr.ocr.image_utils import pil_to_base64_glmocr

        if time.monotonic() < getattr(self, "_rate_limited_until", 0.0):
            raise self._quota_error()

        # Pillow work, threaded off the loop as the HTTP OCR clients do.
        image_b64 = await asyncio.to_thread(pil_to_base64_glmocr, image)
        vision_prompt = self._resolve_prompt(prompt)
        img = InstructorImage.from_raw_base64(image_b64)

        cfg = self._effective_settings.ocr_vision
        hard_timeout = float(cfg.timeout_seconds)
        client = await self._aget_client()

        # Google GenAI: Instructor translates max_tokens only when it's
        # inside generation_config (not as a top-level kwarg).  Also,
        # Instructor auto-injects HARM_CATEGORY_IMAGE_* safety settings
        # for image content, but the v1beta endpoint rejects them.
        if self._provider in ("google", "gemini"):
            extra_kwargs: dict = {
                "generation_config": {"max_tokens": cfg.max_tokens},
                "safety_settings": [],
            }
        else:
            extra_kwargs = {"max_tokens": self._max_tokens_for(image)}
        max_tokens = extra_kwargs.get("max_tokens", cfg.max_tokens)

        last_exc: BaseException | None = None
        for attempt in range(self._MAX_RETRIES):
            is_last = attempt == self._MAX_RETRIES - 1
            try:
                # Re-acquire per attempt: a retry is a fresh API call, and
                # skipping the limiter on retries hammers the API exactly
                # when it is telling us to slow down (429).
                await self._rate_limiter.acquire()
                async with self._breaker:
                    result = await asyncio.wait_for(
                        client.create(
                            response_model=OcrResult,
                            messages=[
                                {
                                    "role": "user",
                                    "content": [vision_prompt, img],
                                }
                            ],
                            **extra_kwargs,
                        ),
                        timeout=hard_timeout,
                    )
                    text: str = result.text
                    self._rate_limited_regions = 0
                    return text
            except Exception as exc:
                from bibr.clients.llm import _is_provider_429, http_status_in_chain

                last_exc = exc
                # Check if transient (retryable). Instructor wraps the SDK's
                # error, so the status is on the error it wraps.
                status = http_status_in_chain(exc)
                transient = isinstance(exc, TimeoutError) or (
                    status is not None and status in self._RETRYABLE_STATUS
                )
                fatal = status is not None and status in self._FATAL_STATUS
                if fatal:
                    from bibr.exceptions import UpstreamServiceError

                    logger.error(
                        "CloudOcrClient(%s) fatal config/auth error (status=%s): %s",
                        self._provider,
                        status,
                        exc,
                    )
                    raise UpstreamServiceError(
                        f"ocr_vision/{self._provider}",
                        f"fatal status {status} — backend misconfigured or unauthorized",
                        original_error=exc,
                    ) from exc
                if is_last and (status == 429 or _is_provider_429(exc)):
                    self._note_rate_limited_region(exc)
                if not transient or is_last:
                    # A cut-off answer names the cap it hit, so a region that
                    # needed more than its budget can be found in the log.
                    cap_note = ""
                    if type(exc).__name__ == "IncompleteOutputException":
                        cap_note = (
                            f" (output cap {max_tokens} tokens, crop {getattr(image, 'size', '?')})"
                        )
                    logger.warning(
                        "CloudOcrClient(%s) failed after %d attempt(s)%s: %s",
                        self._provider,
                        attempt + 1,
                        cap_note,
                        exc,
                    )
                    from bibr.utils.redact import describe_error

                    # Not an empty string: a blank region must show in the
                    # export, not only in this log. No chained cause, so a
                    # dropped connection still costs the region and not the
                    # file, as before.
                    raise CloudOcrRegionError(
                        f"{self._provider} vision OCR failed after {attempt + 1} attempt(s)"
                        f"{cap_note}: {describe_error(exc)}"
                    ) from None

                delay = min(
                    self._RETRY_BASE_DELAY * (2**attempt) + random.uniform(0, 0.5),  # noqa: S311
                    self._RETRY_MAX_DELAY,
                )
                logger.warning(
                    "CloudOcrClient(%s) retry %d/%d: %s — backoff %.1fs",
                    self._provider,
                    attempt + 1,
                    self._MAX_RETRIES,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)

        # Unreachable, but satisfies type checker
        logger.warning("CloudOcrClient(%s) exhausted retries: %s", self._provider, last_exc)
        raise CloudOcrRegionError(f"{self._provider} vision OCR exhausted its retries")

    def _quota_error(self, original_error: BaseException | None = None) -> UpstreamServiceError:
        from bibr.exceptions import UpstreamServiceError

        model = self._effective_model()
        return UpstreamServiceError(
            f"ocr_vision/{self._provider}",
            f"rate limited (429) on {self._RATE_LIMIT_TRIP_REGIONS} regions in a row with "
            f"{model}; the API key's quota is probably used up. Check the provider's quota "
            "page, use a key with a paid tier, or lower OCR_VISION_RATE_LIMIT_RPM",
            original_error=original_error,
        )

    def _note_rate_limited_region(self, exc: BaseException) -> None:
        """Count a region whose retries all ended in 429; trip after a run of them."""
        self._rate_limited_regions = getattr(self, "_rate_limited_regions", 0) + 1
        if self._rate_limited_regions < self._RATE_LIMIT_TRIP_REGIONS:
            return
        self._rate_limited_until = time.monotonic() + self._RATE_LIMIT_COOLDOWN_S
        self._rate_limited_regions = 0
        error = self._quota_error(exc)
        logger.error("CloudOcrClient(%s) %s", self._provider, error)
        raise error from exc

    async def wait_for_server(self) -> None:
        """No-op — cloud providers are always available."""

    async def shutdown(self) -> None:
        """Release resources."""
        from bibr.clients.llm import _aclose_sdk_client

        self._loaded = False
        client, self._client = self._client, None
        await _aclose_sdk_client(getattr(client, "client", None))
        await self._rate_limiter.close()
        logger.info("CloudOcrClient(%s) shut down", self._provider)


# ---------------------------------------------------------------------------
# Register one backend per cloud provider
# ---------------------------------------------------------------------------


class _CloudOptions(TypedDict, total=False):
    settings: GlobalSettings | None
    model: str | None
    base_url: str | None


def _make_provider_backend(provider_name: str) -> type[CloudOcrClient]:
    """Create a CloudOcrClient subclass bound to a specific provider."""

    class _Cls(CloudOcrClient):
        name: ClassVar[str] = provider_name

        def __init__(self, **kw: Unpack[_CloudOptions]):
            super().__init__(provider=provider_name, **kw)

    _Cls.__name__ = f"CloudOcrClient_{provider_name}"
    _Cls.__qualname__ = f"CloudOcrClient_{provider_name}"
    return _Cls


for _provider in ("gemini", "openai", "anthropic"):
    register(_make_provider_backend(_provider))

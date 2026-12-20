"""Provider metadata, concurrent responses and SDK ownership."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bibr.clients import providers
from bibr.clients.llm import LLMClient, usage_file_context
from bibr.config import GlobalSettings
from bibr.exceptions import ProcessingError
from bibr.schemas import EquationComponentLLM, EquationExtractionResult, TitleKeywordsLLM


def test_provider_with_positional_only_default_still_gets_no_arg_constructor():
    class LegacyProvider:
        name = "legacy"

        def __init__(self, settings="default", /):
            self.value = settings

    providers.register(LegacyProvider)
    assert providers.get("legacy", settings=GlobalSettings()).value == "default"


def test_provider_initialization_error_is_not_retried_without_settings():
    class BrokenProvider:
        name = "broken"

        def __init__(self, **kwargs):
            if "settings" in kwargs:
                raise TypeError("invalid configuration")

    providers.register(BrokenProvider)
    with pytest.raises(TypeError, match="invalid configuration"):
        providers.get("broken", settings=GlobalSettings())


@pytest.mark.parametrize(
    ("usage", "expected_input", "expected_cached"),
    [
        (
            SimpleNamespace(
                prompt_tokens=12,
                completion_tokens=2,
                prompt_tokens_details=SimpleNamespace(cached_tokens="unknown"),
            ),
            12,
            0,
        ),
        (
            SimpleNamespace(
                input_tokens=12,
                output_tokens=2,
                cache_read_input_tokens=7,
                cache_creation_input_tokens={"count": 6},
            ),
            19,
            7,
        ),
        (
            SimpleNamespace(
                prompt_token_count=-7,
                candidates_token_count=2,
                total_token_count=float("inf"),
                cached_content_token_count=True,
            ),
            0,
            0,
        ),
    ],
)
async def test_malformed_usage_does_not_discard_a_valid_answer(
    usage, expected_input, expected_cached
):
    answer = TitleKeywordsLLM(title="Valid answer")
    backend = SimpleNamespace(create=AsyncMock(return_value=(answer, SimpleNamespace(usage=usage))))
    settings = GlobalSettings(llm={"model": "m", "track_usage": True})
    client = LLMClient(settings=settings, backend=backend)
    client._limiter = AsyncMock()

    assert await client.extract_title_keywords("doc") is answer
    backend.create.assert_awaited_once()
    assert client.usage["m"] == {
        "input_tokens": expected_input,
        "output_tokens": 2,
        "total_tokens": expected_input + 2,
        "cached_input_tokens": expected_cached,
    }


@pytest.mark.parametrize("failure", [ValueError("bad output"), ProcessingError("invalid response")])
async def test_window_failure_cannot_mask_a_cancelled_sibling(failure):
    client = LLMClient(settings=GlobalSettings(llm={"ref_seg_window_chars": 2}))
    client._segment_window = AsyncMock(side_effect=[failure, asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        await client.segment_references("abcd")


async def test_typed_failure_still_takes_priority_over_generic_window_failure():
    client = LLMClient(settings=GlobalSettings(llm={"ref_seg_window_chars": 2}))
    failure = ProcessingError("invalid response")
    client._segment_window = AsyncMock(side_effect=[ValueError("bad output"), failure])
    with pytest.raises(ProcessingError) as caught:
        await client.segment_references("abcd")
    assert caught.value is failure


async def test_equation_with_omitted_index_defaults_to_first_sentence_only():
    client = LLMClient()
    result = EquationExtractionResult(
        equations=[
            EquationComponentLLM(sentence_index=index, lhs="p", comp="<", rhs=".1")
            for index in (None, -1, 1, 2)
        ]
    )
    client._invoke_structured = AsyncMock(return_value=result)

    equations = await client.extract_equations([(8, "one"), (9, "two")])
    assert [eq.text_id for eq in equations] == [8, 9]
    assert await client.extract_equations([]) == []


async def test_close_clears_protocol_hashes_even_when_client_is_reused():
    client = LLMClient(settings=GlobalSettings(llm={"track_usage": True}))
    with usage_file_context("file"):
        client._record_protocol_hashes({"request": "before"})
        await client.close()
        client._record_protocol_hashes({"request": "after"})
    assert client.protocol_hashes_pop_file("file") == {"unlabeled": {"request": "after"}}


@pytest.mark.parametrize("failure", [RuntimeError("redis failed"), asyncio.CancelledError()])
async def test_failed_limiter_close_still_releases_owned_http_pools(failure):
    client = LLMClient()
    client._limiter = SimpleNamespace(close=AsyncMock(side_effect=failure))
    main, fallback = AsyncMock(), AsyncMock()
    client._client = SimpleNamespace(client=SimpleNamespace(close=main))
    client._json_client = SimpleNamespace(client=SimpleNamespace(close=fallback))

    with pytest.raises(type(failure)):
        await client.close()

    main.assert_awaited_once()
    fallback.assert_awaited_once()
    assert client._client is client._json_client is None

"""Static checks for cache formats, batch schemas and decorated LLM calls."""

from typing import Any, assert_type

from bibr.cache import ResponseCache
from bibr.clients.batch import BatchRequest
from bibr.clients.llm import LLMClient
from bibr.clients.llm_protocol import LlmClient
from bibr.clients.response_cache import RedisResponseCache
from bibr.schemas import CoreMetadataLLM, PaperTypeLabel


async def cache_contracts(raw: ResponseCache, metadata: RedisResponseCache) -> None:
    assert_type(await raw.get("paper"), bytes | None)
    assert_type(await metadata.get("work"), dict[str, Any] | None)
    assert_type(await raw.get_and_lease_alive("paper"), tuple[bytes | None, bool])
    await raw.set("paper", b"paper")
    await metadata.set("work", {"message": "data"}, ttl_seconds=60)
    await raw.set("paper", {})  # type: ignore[arg-type]
    await metadata.set("work", b"data")  # type: ignore[arg-type]


async def client_contracts(client: LLMClient) -> LlmClient:
    BatchRequest("p", PaperTypeLabel, "Classify", "Abstract")
    BatchRequest("p", str, "Classify", "Abstract")  # type: ignore[arg-type]
    assert_type(await client.extract_core_metadata("abstract"), CoreMetadataLLM)
    assert_type(await client.segment_references("references"), list[str])
    await client.segment_references(123)  # type: ignore[arg-type]
    return client

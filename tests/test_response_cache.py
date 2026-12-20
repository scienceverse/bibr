"""Tests for bibr.clients.response_cache.RedisResponseCache."""

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest

redis = pytest.importorskip("redis", reason="redis not installed (optional [cache] dependency)")

from bibr.clients.response_cache import RedisResponseCache


def _make_cache(mock_redis, **kwargs):
    with patch("redis.asyncio.Redis") as cls:
        cls.from_url.return_value = mock_redis
        return RedisResponseCache("redis://x:6379/0", **kwargs)


async def test_get_miss_returns_none_and_counts():
    mock_redis = AsyncMock()
    mock_redis.get = AsyncMock(return_value=None)
    cache = _make_cache(mock_redis)

    assert await cache.get("works:10.1/x") is None
    assert cache.misses == 1
    assert cache.hits == 0
    mock_redis.get.assert_awaited_once_with("crossref:cache:works:10.1/x")


async def test_get_hit_decodes_json_and_counts():
    mock_redis = AsyncMock()
    mock_redis.get = AsyncMock(return_value=json.dumps({"message": "ok"}))
    cache = _make_cache(mock_redis)

    assert await cache.get("works:10.1/x") == {"message": "ok"}
    assert cache.hits == 1
    assert cache.misses == 0


async def test_set_writes_prefixed_key_with_ttl():
    mock_redis = AsyncMock()
    cache = _make_cache(mock_redis, ttl_seconds=99)

    await cache.set("works:10.1/x", {"message": "ok"})
    mock_redis.set.assert_awaited_once_with(
        "crossref:cache:works:10.1/x", json.dumps({"message": "ok"}), ex=99
    )


async def test_get_degrades_to_none_on_redis_error():
    mock_redis = AsyncMock()
    mock_redis.get = AsyncMock(side_effect=ConnectionError("redis down"))
    cache = _make_cache(mock_redis)

    assert await cache.get("works:10.1/x") is None
    assert cache.misses == 0  # connection errors are a bypass, not a miss
    assert cache.hits == 0


async def test_get_decode_failure_counts_as_miss():
    mock_redis = AsyncMock()
    mock_redis.get = AsyncMock(return_value="not-json{")
    cache = _make_cache(mock_redis)

    assert await cache.get("works:10.1/x") is None
    assert cache.misses == 1
    assert cache.hits == 0


@pytest.mark.parametrize("raw", ["null", "true", "42", '"text"', "[{}]", "[" * 2000 + "]" * 2000])
async def test_non_object_and_over_nested_responses_are_misses(raw):
    mock_redis = AsyncMock()
    mock_redis.get.return_value = raw
    mock_redis.mget.return_value = [raw, '{"message":"ok"}', None]
    cache = _make_cache(mock_redis)

    assert await cache.get("bad") is None
    assert await cache.get_many(["bad", "good", "absent"]) == {"good": {"message": "ok"}}
    assert (cache.hits, cache.misses) == (1, 3)


async def test_unserializable_response_does_not_break_enrichment():
    mock_redis = AsyncMock()
    cache = _make_cache(mock_redis)
    await cache.set("works:10.1/x", {"message": object()})
    mock_redis.set.assert_not_called()


async def test_bad_entry_does_not_discard_valid_bulk_writes():
    pipe = Mock(execute=AsyncMock())
    redis_client = Mock()
    redis_client.pipeline.return_value = pipe
    cache = _make_cache(redis_client)
    await cache.set_many({"bad": {"message": object()}})
    pipe.execute.assert_not_awaited()
    await cache.set_many(
        {"good": {"v": 1}, "bad": {"message": object()}, "also": {}}, ttl_seconds=4
    )
    assert pipe.set.call_count == 2
    pipe.set.assert_any_call("crossref:cache:good", json.dumps({"v": 1}), ex=4)
    pipe.set.assert_any_call("crossref:cache:also", "{}", ex=4)
    pipe.execute.assert_awaited_once()


async def test_set_swallows_redis_error():
    mock_redis = AsyncMock()
    mock_redis.set = AsyncMock(side_effect=ConnectionError("redis down"))
    cache = _make_cache(mock_redis)

    # Must not raise.
    await cache.set("works:10.1/x", {"message": "ok"})

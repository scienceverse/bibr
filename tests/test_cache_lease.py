from unittest.mock import AsyncMock, Mock

import pytest

from bibr.cache import ResponseCache


def _cache(redis):
    cache = ResponseCache.__new__(ResponseCache)
    cache._redis = redis
    cache._ttl = 60
    cache._prefix = "test"
    return cache


async def test_try_acquire_lease_is_atomic_and_namespaced():
    redis = AsyncMock()
    redis.set.return_value = True
    lease = await _cache(redis).try_acquire_lease("paper", ttl_seconds=30, ownership_id="owner")
    assert lease is not None
    assert lease.token == "owner"
    redis.set.assert_awaited_once_with("test:flight:paper", "owner", nx=True, ex=30)


async def test_try_acquire_returns_none_when_owned():
    redis = AsyncMock()
    redis.set.return_value = None
    assert await _cache(redis).try_acquire_lease("paper", ttl_seconds=30) is None


async def test_renew_and_release_are_token_safe():
    redis = AsyncMock()
    redis.set.return_value = True
    redis.eval.side_effect = [1, 1]
    lease = await _cache(redis).try_acquire_lease("paper", ttl_seconds=30, ownership_id="owner")
    assert lease is not None
    assert await lease.renew() is True
    assert await lease.release() is True
    renew, release = redis.eval.await_args_list
    assert renew.args[1:] == (1, "test:flight:paper", "owner", 30)
    assert release.args[1:] == (1, "test:flight:paper", "owner")
    assert "get" in renew.args[0].lower()
    assert "expire" in renew.args[0].lower()
    assert "del" in release.args[0].lower()


async def test_non_owner_cannot_renew_or_release():
    redis = AsyncMock()
    redis.set.return_value = True
    redis.eval.side_effect = [0, 0]
    lease = await _cache(redis).try_acquire_lease("paper", ttl_seconds=30, ownership_id="stale")
    assert lease is not None
    assert await lease.renew() is False
    assert await lease.release() is False


@pytest.mark.parametrize("registered", [True, False])
async def test_lease_uses_registered_callable_or_eval(registered):
    redis = AsyncMock()
    redis.set.return_value = True
    renew = AsyncMock(return_value=1)
    release = AsyncMock(return_value=0)
    redis.register_script = Mock(side_effect=[renew, release] if registered else [False, False])
    redis.eval.side_effect = [1, 0, 1, 0]
    cache = _cache(redis)
    for token in ("first", "second"):
        lease = await cache.try_acquire_lease("paper", ttl_seconds=30, ownership_id=token)
        assert lease is not None
        assert await lease.renew() is True
        assert await lease.release() is False
    assert redis.register_script.call_count == 2
    if registered:
        renew.assert_awaited_with(keys=["test:flight:paper"], args=["second", 30])
        release.assert_awaited_with(keys=["test:flight:paper"], args=["second"])
        redis.eval.assert_not_called()
    else:
        assert redis.eval.await_count == 4


async def test_redis_errors_propagate_to_fail_open_caller():
    redis = AsyncMock()
    redis.set.side_effect = ConnectionError("down")
    with pytest.raises(ConnectionError, match="down"):
        await _cache(redis).try_acquire_lease("paper", ttl_seconds=30)


async def test_lease_scripts_stay_with_the_client_that_acquired_each_lease():
    first, second = AsyncMock(), AsyncMock()
    first.register_script = Mock(side_effect=[AsyncMock(return_value=1), AsyncMock(return_value=1)])
    second.register_script = Mock(
        side_effect=[AsyncMock(return_value=0), AsyncMock(return_value=0)]
    )
    cache = _cache(first)
    # Crossref shares the wrapper across loops, each with a separate connection pool.
    cache._client = Mock(side_effect=[first, second])
    a = await cache.try_acquire_lease("a", ttl_seconds=10)
    b = await cache.try_acquire_lease("b", ttl_seconds=10)
    assert await a.renew() and await a.release()
    assert not await b.renew() and not await b.release()

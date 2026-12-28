from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ValidationError

from bibr.clients.batch import AnthropicBatchAdapter, BatchRequest, BatchStatus
from bibr.config import GlobalSettings, LlmOptions


class _DummyOut(BaseModel):
    title: str


def test_batch_defaults():
    opts = LlmOptions()
    assert opts.batch_model == "claude-haiku-5-5"
    assert opts.batch_poll_interval_s == 60


@pytest.mark.parametrize("bad_interval", [0, -1, -60])
def test_batch_poll_interval_setting_rejects_non_positive(bad_interval):
    with pytest.raises(ValidationError):
        LlmOptions(batch_poll_interval_s=bad_interval)


def test_batch_adapter_uses_settings_defaults_and_honors_overrides(monkeypatch):
    settings = GlobalSettings()
    settings.llm.batch_model = "claude-sonnet-4-5"
    settings.llm.batch_poll_interval_s = 12

    adapter = AnthropicBatchAdapter(client=MagicMock(), settings=settings)
    assert adapter.model == "claude-sonnet-4-5"

    explicit = AnthropicBatchAdapter(model="claude-opus-4-1", client=MagicMock(), settings=settings)
    assert explicit.model == "claude-opus-4-1"

    sleeps: list[float] = []
    monkeypatch.setattr("bibr.clients.batch.time.sleep", sleeps.append)

    def _run_with(poll_interval=None):
        statuses = iter(
            [
                BatchStatus("b1", "in_progress", {"succeeded": 0}, ended=False),
                BatchStatus("b1", "ended", {"succeeded": 1}, ended=True),
            ]
        )
        monkeypatch.setattr(adapter, "submit", lambda _reqs: "b1")
        monkeypatch.setattr(adapter, "poll", lambda _bid: next(statuses))
        monkeypatch.setattr(adapter, "retrieve", lambda _bid, _reqs: {"r1": _DummyOut(title="ok")})
        req = BatchRequest(custom_id="r1", schema=_DummyOut, system="sys", user_text="user")
        return adapter.run([req], poll_interval=poll_interval)

    assert _run_with()["r1"] == _DummyOut(title="ok")
    assert sleeps == [12.0]

    sleeps.clear()
    assert _run_with(poll_interval=3.5)["r1"] == _DummyOut(title="ok")
    assert sleeps == [3.5]

    sleeps.clear()
    assert _run_with(poll_interval=0)["r1"] == _DummyOut(title="ok")
    assert sleeps == []


@pytest.mark.parametrize(
    ("setting_val", "override_val"),
    [(-1, None), (0, None), (10, -0.5), (10, float("nan")), (10, float("inf"))],
)
def test_batch_adapter_rejects_invalid_poll_interval_before_submitting(
    monkeypatch, setting_val, override_val
):
    settings = GlobalSettings()
    settings.llm.batch_poll_interval_s = setting_val
    adapter = AnthropicBatchAdapter(client=MagicMock(), settings=settings)

    submitted: list[int] = []
    monkeypatch.setattr(adapter, "submit", lambda reqs: submitted.append(len(reqs)) or "b1")
    req = BatchRequest(custom_id="r1", schema=_DummyOut, system="sys", user_text="user")

    with pytest.raises(ValueError, match="poll_interval|LLM_BATCH_POLL_INTERVAL_S"):
        adapter.run([req], poll_interval=override_val)
    assert submitted == []

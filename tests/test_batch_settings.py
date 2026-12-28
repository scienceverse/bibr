from unittest.mock import MagicMock

from pydantic import BaseModel

from bibr.clients.batch import AnthropicBatchAdapter, BatchRequest, BatchStatus
from bibr.config import GlobalSettings, LlmOptions


class _DummyOut(BaseModel):
    title: str


def test_batch_defaults():
    opts = LlmOptions()
    assert opts.batch_model == "claude-haiku-5-5"
    assert opts.batch_poll_interval_s == 60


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
    res = adapter.run([req])

    assert res["r1"] == _DummyOut(title="ok")
    assert sleeps == [12.0]

import json
import os
import time
from pathlib import Path

import litellm
import pytest
import yaml
from pydantic import BaseModel

from jobhunt.llm.router import AllModelsFailed, DeadlineReached, Router, TierExhausted
from jobhunt.llm.usage import UsageStore


class Out(BaseModel):
    v: int


def _resp(content: str):
    return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": content}}])


def _cfg(tmp_path: Path) -> Path:
    def m(i):
        return {"id": i, "rpm": 1000, "rpd": 100, "family": i, "key_env": "K_" + i.upper()}

    p = tmp_path / "models.yaml"
    p.write_text(yaml.safe_dump({"A": [m("a1"), m("a2")], "B": [m("b1")]}))
    return p


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    for k in ("K_A1", "K_A2", "K_B1"):
        monkeypatch.setenv(k, "x")


class CallLog(list):
    def __init__(self):
        super().__init__()
        self.behavior = {}


@pytest.fixture
def calls(monkeypatch):
    log = CallLog()

    async def fake(model, messages, **kw):
        log.append((model, messages))
        r = log.behavior[model]
        if isinstance(r, list):
            r = r.pop(0)
        if isinstance(r, Exception):
            raise r
        return _resp(r)

    monkeypatch.setattr(litellm, "acompletion", fake)
    return log


async def _nosleep(_):
    return None


def mk(tmp_path, **kw):
    kw.setdefault("sleep", _nosleep)
    return Router(_cfg(tmp_path), log_path=tmp_path / "llm.jsonl", **kw)


def daily():
    return litellm.RateLimitError("quota exceeded: 20 requests per day", llm_provider="x", model="m")


async def test_falls_through_on_bad_json(tmp_path, calls):
    calls.behavior.update(a1="sure! here you go", a2='noise {"v": 2} tail')
    r = mk(tmp_path)
    assert (await r.structured("A", "hi", Out)).v == 2
    assert [c[0] for c in calls] == ["a1", "a1", "a2"]
    lines = [json.loads(x) for x in (tmp_path / "llm.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and lines[-1]["ok"] is True


async def test_daily_quota_marks_exhausted_and_moves_on(tmp_path, calls):
    calls.behavior.update(a1=daily(), a2=['{"v":1}', '{"v":2}', '{"v":3}'])
    usage = UsageStore(tmp_path / "u.db")
    r = mk(tmp_path, usage=usage)
    await r.structured("A", "hi", Out)
    await r.structured("A", "hi", Out)
    assert [c[0] for c in calls] == ["a1", "a2", "a2"]
    # persists across Router instances
    await mk(tmp_path, usage=usage).structured("A", "hi", Out)
    assert [c[0] for c in calls] == ["a1", "a2", "a2", "a2"]


async def test_tier_exhausted_never_downgrades(tmp_path, calls):
    calls.behavior.update(a1=daily(), a2=daily(), b1='{"v":1}')
    r = mk(tmp_path)
    with pytest.raises(TierExhausted) as e:
        await r.structured("A", "hi", Out)
    assert e.value.tier == "A"
    assert "b1" not in [c[0] for c in calls]


async def test_only_admitted_models_used(tmp_path, calls):
    calls.behavior.update(a1='{"v":1}', a2='{"v":2}')
    r = mk(tmp_path, admitted={"a2"})
    assert (await r.structured("A", "hi", Out)).v == 2
    assert [c[0] for c in calls] == ["a2"]


async def test_missing_key_skipped_not_exhausted(tmp_path, calls, monkeypatch):
    monkeypatch.delenv("K_A1")
    calls.behavior.update(a1='{"v":1}', a2='{"v":2}')
    usage = UsageStore(tmp_path / "u.db")
    r = mk(tmp_path, usage=usage)
    await r.structured("A", "hi", Out)
    assert [c[0] for c in calls] == ["a2"]
    assert not usage.is_exhausted("a1", 100)
    monkeypatch.delenv("K_A2")
    with pytest.raises(AllModelsFailed):
        await r.structured("A", "hi", Out)


async def test_rpd_counter_blocks(tmp_path, calls):
    calls.behavior.update(a1='{"v":1}', a2='{"v":2}')
    usage = UsageStore(tmp_path / "u.db")
    for _ in range(100):
        usage.record_call("a1")
    r = mk(tmp_path, usage=usage)
    await r.structured("A", "hi", Out)
    assert [c[0] for c in calls] == ["a2"]


async def test_per_minute_429_sleeps_and_retries(tmp_path, calls):
    slept = []

    async def sl(s):
        slept.append(s)

    calls.behavior.update(
        a1=[litellm.RateLimitError("slow down", llm_provider="x", model="m"), '{"v":1}']
    )
    r = mk(tmp_path, sleep=sl)
    assert (await r.structured("A", "hi", Out)).v == 1
    assert slept and slept[0] <= 60
    assert [c[0] for c in calls] == ["a1", "a1"]


async def test_prompt_is_redacted_before_send(tmp_path, calls):
    calls.behavior.update(a1='{"v":1}')
    r = mk(tmp_path, secrets=["Asha Verma"])
    await r.structured("A", "Asha Verma mail a@example.com phone +91 98765 43210", Out)  # leak-scan: allow
    sent = json.dumps(calls[0][1])
    assert "Asha" not in sent and "a@example.com" not in sent and "98765" not in sent  # leak-scan: allow


async def test_bad_json_everywhere_raises_all_models_failed(tmp_path, calls):
    calls.behavior.update(a1="nope", a2="nope")
    with pytest.raises(AllModelsFailed) as e:
        await mk(tmp_path).structured("A", "hi", Out)
    assert e.value.tier == "A"


async def test_server_errors_everywhere_raise_all_models_failed(tmp_path, calls):
    calls.behavior.update(a1=RuntimeError("500"), a2=RuntimeError("401"))
    with pytest.raises(AllModelsFailed):
        await mk(tmp_path).structured("A", "hi", Out)


async def test_quota_exhaustion_in_call_still_raises_tier_exhausted(tmp_path, calls):
    calls.behavior.update(a1=daily(), a2="nope")
    with pytest.raises(TierExhausted):
        await mk(tmp_path).structured("A", "hi", Out)


class _Err429(Exception):
    status_code = 429


async def test_generic_429_with_daily_text_marks_exhausted(tmp_path, calls):
    calls.behavior.update(a1=_Err429("limit: 50 requests per day"), a2='{"v":2}')
    usage = UsageStore(tmp_path / "u.db")
    r = mk(tmp_path, usage=usage)
    assert (await r.structured("A", "hi", Out)).v == 2
    assert usage.is_exhausted("a1", 100)


async def test_deadline_stops_minute_wait(tmp_path, calls):
    slept = []

    async def sl(s):
        slept.append(s)

    calls.behavior.update(
        a1=[litellm.RateLimitError("slow down", llm_provider="x", model="m")] * 3
    )
    r = mk(tmp_path, sleep=sl)
    with pytest.raises(DeadlineReached):
        await r.structured("A", "hi", Out, deadline=time.monotonic() + 1)
    assert slept == []


async def test_deadline_in_past_raises_before_any_call(tmp_path, calls):
    with pytest.raises(DeadlineReached):
        await mk(tmp_path).structured("A", "hi", Out, deadline=time.monotonic() - 1)
    assert list(calls) == []


async def test_cloudflare_secret_names_are_mapped(tmp_path, monkeypatch):
    for k in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_KEY"):
        monkeypatch.setenv(k, "tmp")
        monkeypatch.delenv(k)
    monkeypatch.setenv("CF_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CF_API_TOKEN", "tok")
    mk(tmp_path)
    assert os.environ["CLOUDFLARE_ACCOUNT_ID"] == "acct"
    assert os.environ["CLOUDFLARE_API_KEY"] == "tok"


def test_models_yaml_cloudflare_uses_cf_api_token():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "models.yaml").read_text())
    cf = [m for m in cfg["B"] if m["id"].startswith("cloudflare/")]
    assert cf and all(m["key_env"] == "CF_API_TOKEN" for m in cf)

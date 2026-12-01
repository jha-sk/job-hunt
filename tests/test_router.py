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


UPSTREAM = "OpenrouterException - model is temporarily rate-limited upstream. Please retry shortly"


def _rl(msg="slow down", retry_after=None):
    import types

    e = litellm.RateLimitError(msg, llm_provider="x", model="m")
    if retry_after is not None:
        e.response = types.SimpleNamespace(headers={"retry-after": str(retry_after)})
    return e


async def test_upstream_429_moves_on_after_two_without_exhausting(tmp_path, calls):
    slept = []

    async def sl(s):
        slept.append(s)

    calls.behavior.update(a1=[_rl(UPSTREAM)] * 5, a2='{"v":2}')
    usage = UsageStore(tmp_path / "u.db")
    r = mk(tmp_path, sleep=sl, usage=usage)
    assert (await r.structured("A", "hi", Out)).v == 2
    assert [c[0] for c in calls] == ["a1", "a1", "a2"]
    assert not usage.is_exhausted("a1", 100)


async def test_total_sleep_capped_at_90s_per_call(tmp_path, calls):
    slept = []

    async def sl(s):
        slept.append(s)

    calls.behavior.update(a1=[_rl(retry_after=50)] * 5, a2=[_rl(retry_after=50)] * 5)
    r = mk(tmp_path, sleep=sl)
    with pytest.raises(AllModelsFailed):
        await r.structured("A", "hi", Out)
    assert sum(slept) <= 90
    assert slept  # it did wait for something


def _pcfg(tmp_path, providers, models):
    p = tmp_path / "pm.yaml"
    p.write_text(yaml.safe_dump({"providers": providers, "A": models, "B": []}))
    return p


def _pm(i, **kw):
    return {"id": i, "rpm": 1000, "rpd": 100, "family": "f", "key_env": "K_A1", **kw}


async def test_provider_budget_skips_both_models(tmp_path, calls):
    cfg = _pcfg(tmp_path, {"p": {"rpd": 3}}, [_pm("p/x"), _pm("p/y")])
    calls.behavior.update({"p/x": '{"v":1}', "p/y": '{"v":2}'})
    usage = UsageStore(tmp_path / "u.db")
    usage.record_call("p/y", "p")  # a different model of the same provider counts
    r = Router(cfg, usage=usage, log_path=tmp_path / "l.jsonl", sleep=_nosleep)
    await r.structured("A", "hi", Out)
    await r.structured("A", "hi", Out)
    n = len(calls)
    with pytest.raises(TierExhausted) as e:
        await r.structured("A", "hi", Out)
    assert len(calls) == n and "provider budget" in (e.value.reason or "")
    assert usage.provider_calls_today("p") == 3


async def test_explicit_provider_field_overrides_prefix(tmp_path, calls):
    cfg = _pcfg(tmp_path, {"q": {"rpd": 1}}, [_pm("zzz/x", provider="q"), _pm("p/y")])
    calls.behavior.update({"zzz/x": '{"v":1}', "p/y": '{"v":2}'})
    r = Router(cfg, log_path=tmp_path / "l.jsonl", sleep=_nosleep)
    assert (await r.structured("A", "hi", Out)).v == 1
    assert (await r.structured("A", "hi", Out)).v == 2  # q spent -> falls to p/y
    assert [c[0] for c in calls] == ["zzz/x", "p/y"]


async def test_log_records_redacted_truncated_error(tmp_path, calls):
    msg = "bad key sk-or-v1-abcdef123456 and SECRETKEY " + "x" * 300
    calls.behavior.update(a1=RuntimeError(msg), a2='{"v":1}')
    r = mk(tmp_path, secrets=["SECRETKEY"])
    await r.structured("A", "PROMPTTEXT", Out)
    lines = [json.loads(x) for x in (tmp_path / "llm.jsonl").read_text().splitlines()]
    err = lines[0]["error"]
    assert err.startswith("RuntimeError: ") and "SECRETKEY" not in err and "sk-or-v1" not in err
    assert len(err) <= len("RuntimeError: ") + 120 and "PROMPTTEXT" not in err
    assert "error" not in lines[1]


def test_models_yaml_openrouter_budget_and_order():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "models.yaml").read_text())
    assert cfg["providers"]["openrouter"]["rpd"] == 50
    ids = [m["id"] for m in cfg["B"]]
    light = "openrouter/nvidia/nemotron-3.5-lightning:free"
    vl = "openrouter/nvidia/nemotron-3.5-super-vl:free"
    gemma = "openrouter/google/gemma-4-26b-a4b-it:free"
    assert ids.index(light) < ids.index(vl) < ids.index(gemma)
    assert ids.index("gemini/gemini-3.5-flash-lite") < ids.index(light)


# ---- opencode-cli transport -------------------------------------------------------------

import shutil
import stat
import sys

from jobhunt.llm import opencode_cli


def _fake_opencode(tmp_path, monkeypatch, body: str) -> Path:
    """Install a fake `opencode` on PATH. `body` is Python run with argv; it may print/exit."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    exe = bindir / "opencode"
    exe.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "rec = {'argv': sys.argv[1:], 'cwd': os.getcwd(),\n"
        "       'cfg': open('opencode.json').read() if os.path.exists('opencode.json') else None}\n"
        f"with open({str(tmp_path / 'calls.jsonl')!r}, 'a') as f:\n"
        "    f.write(json.dumps(rec) + '\\n')\n" + body
    )
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return exe


def _ok_body(text: str) -> str:
    ev = [
        {"type": "step_start", "part": {"type": "step-start"}},
        {"type": "text", "part": {"type": "text", "text": text}},
        {"type": "step_finish", "part": {"type": "step-finish"}},
    ]
    return "".join(f"print({json.dumps(json.dumps(e))})\n" for e in ev)


LIMIT_BODY = (
    "print(json.dumps({'type': 'error', 'error': {'type': 'provider.free-limit', "
    "'message': 'Free usage limit reached', 'status': 429, 'response': {'body': "
    "'FreeUsageLimitError: Free models work in OpenCode'}}}))\nsys.exit(1)\n"
)


def _oc_cfg(tmp_path: Path, ids=("opencode/m1", "opencode/m2")) -> Path:
    models = [
        {"id": i, "rpm": 1000, "rpd": 100, "family": i, "transport": "opencode-cli"} for i in ids
    ]
    p = tmp_path / "oc.yaml"
    p.write_text(yaml.safe_dump({"providers": {"opencode": {"rpd": 200}}, "A": models, "B": []}))
    return p


def _oc_router(tmp_path, **kw):
    kw.setdefault("sleep", _nosleep)
    return Router(_oc_cfg(tmp_path), log_path=tmp_path / "llm.jsonl", **kw)


def _recorded(tmp_path):
    return [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]


async def test_opencode_returns_parsed_model(tmp_path, monkeypatch):
    _fake_opencode(tmp_path, monkeypatch, _ok_body('here: {"v": 7}'))
    usage = UsageStore(tmp_path / "u.db")
    assert (await _oc_router(tmp_path, usage=usage).structured("A", "hi", Out)).v == 7
    argv = _recorded(tmp_path)[0]["argv"]
    assert argv[0] == "run" and "opencode/m1" in argv and "--archived" in argv
    assert "--auto" not in argv and "--format" in argv
    assert usage.provider_calls_today("opencode") == 1
    line = json.loads((tmp_path / "llm.jsonl").read_text().splitlines()[-1])
    assert line["ok"] is True and line["tokens"] == 0 and line["model"] == "opencode/m1"


async def test_opencode_usage_limit_marks_exhausted_and_next_model(tmp_path, monkeypatch):
    _fake_opencode(
        tmp_path,
        monkeypatch,
        "if 'opencode/m1' in sys.argv:\n"
        + "".join("    " + ln + "\n" for ln in LIMIT_BODY.splitlines())
        + "else:\n"
        + "".join("    " + ln + "\n" for ln in _ok_body('{"v": 2}').splitlines()),
    )
    usage = UsageStore(tmp_path / "u.db")
    r = _oc_router(tmp_path, usage=usage)
    assert (await r.structured("A", "hi", Out)).v == 2
    assert usage.is_exhausted("opencode/m1", 100)
    await r.structured("A", "hi", Out)
    models = [next(a for a in c["argv"] if a.startswith("opencode/")) for c in _recorded(tmp_path)]
    assert models == ["opencode/m1", "opencode/m2", "opencode/m2"]


async def test_opencode_all_limited_raises_tier_exhausted(tmp_path, monkeypatch):
    _fake_opencode(tmp_path, monkeypatch, LIMIT_BODY)
    with pytest.raises(TierExhausted):
        await _oc_router(tmp_path).structured("A", "hi", Out)


async def test_opencode_timeout_moves_to_next_model(tmp_path, monkeypatch):
    _fake_opencode(
        tmp_path,
        monkeypatch,
        "if 'opencode/m1' in sys.argv:\n    import time; time.sleep(30)\n"
        + "".join(ln + "\n" for ln in _ok_body('{"v": 3}').splitlines()),
    )
    monkeypatch.setattr(opencode_cli, "DEFAULT_TIMEOUT_S", 0.5)
    usage = UsageStore(tmp_path / "u.db")
    r = _oc_router(tmp_path, usage=usage)
    assert (await r.structured("A", "hi", Out)).v == 3
    assert not usage.is_exhausted("opencode/m1", 100)


async def test_opencode_nonzero_exit_moves_on(tmp_path, monkeypatch):
    _fake_opencode(
        tmp_path,
        monkeypatch,
        "if 'opencode/m1' in sys.argv:\n    print('boom'); sys.exit(3)\n"
        + "".join(ln + "\n" for ln in _ok_body('{"v": 4}').splitlines()),
    )
    assert (await _oc_router(tmp_path).structured("A", "hi", Out)).v == 4


async def test_opencode_bad_json_retries_once_then_next(tmp_path, monkeypatch):
    _fake_opencode(
        tmp_path,
        monkeypatch,
        "if 'opencode/m1' in sys.argv:\n"
        + "".join("    " + ln + "\n" for ln in _ok_body("no json").splitlines())
        + "else:\n"
        + "".join("    " + ln + "\n" for ln in _ok_body('{"v": 5}').splitlines()),
    )
    assert (await _oc_router(tmp_path).structured("A", "hi", Out)).v == 5
    assert len(_recorded(tmp_path)) == 3


async def test_opencode_missing_binary_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert shutil.which("opencode") is None
    usage = UsageStore(tmp_path / "u.db")
    r = _oc_router(tmp_path, usage=usage)
    with pytest.raises(AllModelsFailed):
        await r.structured("A", "hi", Out)
    assert not usage.is_exhausted("opencode/m1", 100)


async def test_opencode_runs_in_temp_dir_with_deny_all_config(tmp_path, monkeypatch):
    _fake_opencode(tmp_path, monkeypatch, _ok_body('{"v": 1}'))
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo)
    await _oc_router(tmp_path).structured("A", "hi", Out)
    rec = _recorded(tmp_path)[0]
    cwd = Path(rec["cwd"]).resolve()
    assert repo != cwd and repo not in cwd.parents and cwd not in (repo / "src", repo / "tests")
    perm = json.loads(rec["cfg"])["permission"]
    for tool in ("edit", "bash", "webfetch", "write", "read", "task"):
        assert perm[tool] == "deny"
    assert perm["*"] == "deny"
    assert not cwd.exists()  # temp dir deleted afterwards


async def test_opencode_long_prompt_uses_file(tmp_path, monkeypatch):
    _fake_opencode(tmp_path, monkeypatch, _ok_body('{"v": 1}'))
    await opencode_cli.complete("opencode/m1", "x" * 200_000, 10)
    argv = _recorded(tmp_path)[0]["argv"]
    assert not any(len(a) > 100_000 for a in argv)
    assert any(a == "--file" or a.startswith("--file=") or a == "-f" for a in argv)


def test_models_yaml_opencode_entries():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "models.yaml").read_text())
    assert cfg["providers"]["opencode"]["rpd"] == 200
    for tier in ("A", "B"):
        for m in cfg[tier]:
            if m["id"].startswith("opencode/"):
                assert m["transport"] == "opencode-cli" and "key_env" not in m and m["rpm"] == 10
    b = [m["id"] for m in cfg["B"]]
    a = [m["id"] for m in cfg["A"]]
    assert b.index("gemini/gemini-3.5-flash-lite") < b.index("opencode/nemotron-3.5-lightning-free")
    assert b.index("opencode/hy4-flash-free") < b.index("openrouter/nvidia/nemotron-3.5-lightning:free")
    assert a.index("gemini/gemini-3.8-flash") < a.index("opencode/deepseek-v4.1-flash-free")
    assert a.index("opencode/big-pickle") < a.index("groq/openai/gpt-oss-120b")


async def test_model_extra_body_is_passed_to_provider(tmp_path, monkeypatch):
    cfg = tmp_path / "models.yaml"
    m = {"id": "r1", "rpm": 1000, "rpd": 100, "family": "r", "key_env": "K_A1",
         "extra_body": {"reasoning": {"effort": "low"}}}
    cfg.write_text(yaml.safe_dump({"A": [], "B": [m]}))
    seen = {}

    async def fake(model, messages, **kw):
        seen.update(kw)
        return _resp('{"v": 1}')

    monkeypatch.setattr(litellm, "acompletion", fake)
    r = Router(cfg, log_path=tmp_path / "llm.jsonl", sleep=_nosleep)
    assert (await r.structured("B", "p", Out)).v == 1
    assert seen["extra_body"] == {"reasoning": {"effort": "low"}}


async def test_no_extra_body_unless_configured(tmp_path, monkeypatch):
    seen = {}

    async def fake(model, messages, **kw):
        seen.update(kw)
        return _resp('{"v": 1}')

    monkeypatch.setattr(litellm, "acompletion", fake)
    await mk(tmp_path).structured("B", "p", Out)
    assert "extra_body" not in seen


def test_cooldown_blocks_then_expires(tmp_path):
    now = [1000.0]
    usage = UsageStore(tmp_path / "u.db", clock=lambda: now[0])
    usage.mark_cooldown("m", 3600)
    assert usage.is_exhausted("m", 100)
    now[0] += 3601
    assert not usage.is_exhausted("m", 100)


async def test_opencode_usage_limit_is_a_cooldown_not_a_whole_day(tmp_path, monkeypatch):
    from jobhunt.llm import router as router_mod

    _fake_opencode(tmp_path, monkeypatch, LIMIT_BODY)
    now = [1000.0]
    usage = UsageStore(tmp_path / "u.db", clock=lambda: now[0])
    r = _oc_router(tmp_path, usage=usage)
    with pytest.raises(TierExhausted):
        await r.structured("A", "hi", Out)
    assert usage.is_exhausted("opencode/m1", 100)
    now[0] += router_mod.OPENCODE_COOLDOWN_S + 1
    assert not usage.is_exhausted("opencode/m1", 100)


async def test_opencode_retry_after_sets_the_cooldown(tmp_path, monkeypatch):
    body = LIMIT_BODY.replace("'status': 429,", "'status': 429, 'retryAfterMs': 7200000,")
    _fake_opencode(tmp_path, monkeypatch, body)
    now = [1000.0]
    usage = UsageStore(tmp_path / "u.db", clock=lambda: now[0])
    with pytest.raises(TierExhausted):
        await _oc_router(tmp_path, usage=usage).structured("A", "hi", Out)
    now[0] += 7100
    assert usage.is_exhausted("opencode/m1", 100)  # still inside the 2 h the server asked for
    now[0] += 200
    assert not usage.is_exhausted("opencode/m1", 100)

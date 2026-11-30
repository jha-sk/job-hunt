import shutil
from dataclasses import replace
from pathlib import Path

import httpx
import respx
from test_sources import BOARDS, _mock_all

from jobhunt import cli
from jobhunt.llm.router import TierExhausted
from jobhunt.models import Eligibility
from jobhunt.pipeline import RunConfig, run
from jobhunt.score import JDFacts

ROOT = Path(__file__).resolve().parents[1]
FX_BODY = {"rates": {"USD": 1.0, "INR": 88.0, "EUR": 0.92, "GBP": 0.79}}


class StubRouter:
    def __init__(self, fail_after: int | None = None):
        self.calls = 0
        self.fail_after = fail_after

    async def structured(self, tier, prompt, schema):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise TierExhausted(tier)
        self.calls += 1
        return JDFacts(
            must_haves=["Python"], nice_to_haves=[], years_min=2, remote_scope="worldwide",
            onsite_city=None, salary_text=None, seniority="mid",
        )


def _cfg(tmp_path, router, **kw) -> RunConfig:
    boards = tmp_path / "boards.yaml"
    boards.write_text(
        "greenhouse: [gitlab]\nlever: [palantir]\nashby: [ashby]\n"
    )
    profile = tmp_path / "profile.yaml"
    shutil.copy(ROOT / "config" / "profile.example.yaml", profile)
    return RunConfig(
        profile_path=profile, db_path=tmp_path / "state" / "jobhunt.db",
        models_cfg=ROOT / "config" / "models.yaml", boards_cfg=boards,
        dry_run=True, data_dir=tmp_path, logs_dir=tmp_path / "logs", router=router, **kw,
    )


ALL_HOSTS = [
    "boards-api.greenhouse.io", "api.lever.co", "api.ashbyhq.com", "remotive.com",
    "remoteok.com", "himalayas.app", "jobicy.com", "weworkremotely.com", "hn.algolia.com",
]


def _mock(router: respx.MockRouter, drop: list[str] | None = None, fx_down: bool = False) -> None:
    _mock_all(router)
    if fx_down:
        router.get(host="open.er-api.com").mock(side_effect=httpx.ConnectError("down"))
    else:
        router.get(host="open.er-api.com").respond(200, json=FX_BODY)
    for host in drop or []:
        router.get(host=host).mock(side_effect=httpx.ConnectError("down"))


async def test_pipeline_end_to_end_offline(tmp_path):
    assert BOARDS
    with respx.mock(assert_all_called=False) as r:
        _mock(r)
        s = await run(_cfg(tmp_path, StubRouter()))
    c = s.counts
    assert c["fetched"] > 0 and c["new"] <= c["fetched"]
    assert c["eligible"] + c["stretch"] + c["ineligible"] == c["new"]
    keys = [(t.eligibility != Eligibility.ELIGIBLE, -t.rank) for t in s.top]
    assert keys == sorted(keys)
    assert s.failed_stages == []
    assert list((tmp_path / "logs").glob("digest-*.html"))


async def test_pipeline_defers_on_tier_exhausted(tmp_path):
    with respx.mock(assert_all_called=False) as r:
        _mock(r)
        s = await run(_cfg(tmp_path, StubRouter(fail_after=2)))
    assert s.counts["new"] > 2
    assert s.counts["extracted"] == 2
    assert s.counts["deferred"] == s.counts["eligible"] + s.counts["stretch"] - 2
    assert s.counts["deferred"] > 0
    assert s.failed_stages == []
    html = next((tmp_path / "logs").glob("digest-*.html")).read_text()
    assert "waiting for quota" in html


async def test_deferred_jobs_are_requeued_next_run(tmp_path):
    with respx.mock(assert_all_called=False) as r:
        _mock(r)
        first = await run(_cfg(tmp_path, StubRouter(fail_after=0)))
        second = await run(_cfg(tmp_path, StubRouter()))
    assert first.counts["extracted"] == 0 and first.counts["deferred"] > 0
    assert second.counts["new"] == 0
    assert second.counts["extracted"] == first.counts["deferred"]


async def test_no_admitted_models_defers_everything(tmp_path):
    with respx.mock(assert_all_called=False) as r:
        _mock(r)
        s = await run(_cfg(tmp_path, None))
    assert s.counts["extracted"] == 0
    assert s.counts["deferred"] == s.counts["eligible"] + s.counts["stretch"]
    html = next((tmp_path / "logs").glob("digest-*.html")).read_text()
    assert "no admitted models" in html and "jobhunt eval --tier B" in html


async def test_failed_source_marks_stage_but_continues(tmp_path):
    with respx.mock(assert_all_called=False) as r:
        _mock(r, drop=["remotive.com"])
        s = await run(_cfg(tmp_path, StubRouter()))
    assert "harvest" not in s.failed_stages  # 1 of 9 sources is under the 20% threshold
    assert any("remotive" in w for w in s.warnings)
    assert s.per_source["remotive"].error
    assert s.counts["fetched"] > 0 and s.counts["extracted"] > 0


async def test_many_failed_sources_fail_harvest_stage(tmp_path):
    with respx.mock(assert_all_called=False) as r:
        _mock(r, drop=["remotive.com", "remoteok.com"])  # 2 of 9 > 20%
        s = await run(_cfg(tmp_path, StubRouter()))
    assert "harvest" in s.failed_stages
    assert s.counts["fetched"] > 0 and s.counts["extracted"] > 0


async def test_zero_fetched_fails_harvest_and_keeps_deferred(tmp_path):
    with respx.mock(assert_all_called=False) as r:
        _mock(r)
        first = await run(_cfg(tmp_path, StubRouter(fail_after=0)))
    with respx.mock(assert_all_called=False) as r:
        _mock(r, drop=ALL_HOSTS)
        mid = await run(_cfg(tmp_path, StubRouter()))
    assert "harvest" in mid.failed_stages and mid.counts["extracted"] == 0
    with respx.mock(assert_all_called=False) as r:
        _mock(r)
        last = await run(_cfg(tmp_path, StubRouter()))
    assert last.counts["extracted"] == first.counts["deferred"]


async def test_time_budget_defers_rest(tmp_path):
    ticks = iter(range(0, 100_000, 1000))
    with respx.mock(assert_all_called=False) as r:
        _mock(r)
        cfg = replace(_cfg(tmp_path, StubRouter()), time_budget_s=1500, clock=lambda: next(ticks))
        s = await run(cfg)
    assert s.counts["extracted"] == 1
    assert s.counts["deferred"] == s.counts["eligible"] + s.counts["stretch"] - 1
    assert "time budget" in next((tmp_path / "logs").glob("digest-*.html")).read_text()


async def test_fx_failure_uses_fallback_with_warning(tmp_path):
    with respx.mock(assert_all_called=False) as r:
        _mock(r, fx_down=True)
        s = await run(_cfg(tmp_path, StubRouter()))
    assert any("fx" in w.lower() for w in s.warnings)
    assert s.failed_stages == []


async def test_ranked_counts_are_post_recheck(tmp_path):
    with respx.mock(assert_all_called=False) as r:
        _mock(r)
        s = await run(_cfg(tmp_path, StubRouter()))
    assert s.ranked_eligible + s.ranked_stretch == len(s.ranked_all) > 0
    assert s.ranked_eligible == sum(t.eligibility == Eligibility.ELIGIBLE for t in s.ranked_all)


async def test_non_dry_run_without_email_env_fails_notify(tmp_path, monkeypatch):
    for k in ("GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "DIGEST_RECIPIENT_EMAIL"):
        monkeypatch.delenv(k, raising=False)
    with respx.mock(assert_all_called=False) as r:
        _mock(r)
        s = await run(replace(_cfg(tmp_path, StubRouter()), dry_run=False))
    assert "notify" in s.failed_stages
    assert list((tmp_path / "logs").glob("digest-*.html"))


async def test_digest_has_no_profile_pii(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBHUNT_REDACT", "Zorp Secret")
    (tmp_path / "answers.yaml").write_text("phone: '+91 98765 43210'\nnested:\n  email: a@example.com\n")  # leak-scan: allow
    with respx.mock(assert_all_called=False) as r:
        _mock(r)
        await run(_cfg(tmp_path, StubRouter()))
    html = next((tmp_path / "logs").glob("digest-*.html")).read_text()
    for v in ("Zorp Secret", "98765 43210", "a@example.com"):  # leak-scan: allow
        assert v not in html


def test_redaction_secrets_skip_common_words(tmp_path, monkeypatch):
    from jobhunt.pipeline import redaction_secrets

    monkeypatch.delenv("JOBHUNT_REDACT", raising=False)
    (tmp_path / "answers.yaml").write_text(
        "relocate: 'Yes'\ncountry: India\nyears: 5\nphone: '+91 98765 43210'\n"  # leak-scan: allow
        "addr: 12 Park Street Delhi\nmail: me@example.com\n"
    )
    got = redaction_secrets(tmp_path)
    assert "Yes" not in got and "India" not in got and "5" not in got
    assert "+91 98765 43210" in got and "me@example.com" in got and "12 Park Street Delhi" in got  # leak-scan: allow


def test_cli_exit_code_and_dry_run_env(monkeypatch):
    assert cli.exit_code(type("S", (), {"failed_stages": []})()) == 0
    assert cli.exit_code(type("S", (), {"failed_stages": ["x"]})()) == 1
    monkeypatch.setenv("JOBHUNT_DRY_RUN", "true")
    assert cli.is_dry_run(False) is True
    monkeypatch.setenv("JOBHUNT_DRY_RUN", "false")
    assert cli.is_dry_run(False) is False and cli.is_dry_run(True) is True

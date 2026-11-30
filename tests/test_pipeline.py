import shutil
from dataclasses import replace
from pathlib import Path

import httpx
import respx
from test_sources import BOARDS, _mock_all

from jobhunt import cli
from jobhunt.llm.router import AllModelsFailed, TierExhausted
from jobhunt.models import Eligibility, Job
from jobhunt.pipeline import RunConfig, run
from jobhunt.score import JDFacts
from jobhunt.sources.base import HarvestReport, SourceResult

ROOT = Path(__file__).resolve().parents[1]
FX_BODY = {"rates": {"USD": 1.0, "INR": 88.0, "EUR": 0.92, "GBP": 0.79}}


class StubRouter:
    def __init__(self, fail_after: int | None = None):
        self.calls = 0
        self.fail_after = fail_after

    async def structured(self, tier, prompt, schema, deadline=None):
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


async def test_pipeline_defers_on_tier_exhausted(tmp_path, monkeypatch):
    _patch_harvest(monkeypatch, [_job(i) for i in range(1, 6)])
    s = await run(_cfg(tmp_path, StubRouter(fail_after=2), fx={"USD": 1.0, "INR": 88.0}))
    assert s.counts["extracted"] == 2
    assert s.counts["deferred"] == s.counts["eligible"] + s.counts["stretch"] - 2 == 3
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


def _job(i: int, location="Remote", description="Python backend role.", title="Software Engineer"):
    return Job(
        id=f"j{i}", source="t", company=f"Co{i}", title=title, url=f"https://jobs.example.com/{i}",
        location=location, description=description, remote=True if location == "Remote" else None,
    )


def _patch_harvest(monkeypatch, jobs):
    from jobhunt import pipeline

    async def fake(sources, client):
        return HarvestReport(jobs=list(jobs), per_source={"t": SourceResult(count=len(jobs))})

    monkeypatch.setattr(pipeline, "harvest", fake)


class FailingRouter(StubRouter):
    def __init__(self, exc_for: dict[int, Exception]):
        super().__init__()
        self.exc_for = exc_for
        self.n = 0

    async def structured(self, tier, prompt, schema, deadline=None):
        self.n += 1
        if self.n in self.exc_for:
            raise self.exc_for[self.n]
        return await super().structured(tier, prompt, schema, deadline)


async def test_all_models_failed_defers_only_that_job(tmp_path, monkeypatch):
    _patch_harvest(monkeypatch, [_job(i) for i in range(3)])
    router = FailingRouter({1: AllModelsFailed("B")})
    s = await run(_cfg(tmp_path, router, fx={"USD": 1.0, "INR": 88.0}))
    assert s.counts["extracted"] == 2 and s.counts["deferred"] == 1
    assert router.n == 3  # kept going after the failure
    html = next((tmp_path / "logs").glob("digest-*.html")).read_text()
    assert "all models failed" in html and "waiting for quota" not in html


async def test_deferred_rows_survive_until_extracted(tmp_path, monkeypatch):
    from jobhunt.db import Store

    _patch_harvest(monkeypatch, [_job(i) for i in range(2)])
    await run(_cfg(tmp_path, StubRouter(fail_after=0), fx={"USD": 1.0, "INR": 88.0}))
    store = Store(tmp_path / "state" / "jobhunt.db")
    assert len(store.peek_deferred(10)) == 2

    class Crash(StubRouter):
        async def structured(self, tier, prompt, schema, deadline=None):
            raise KeyboardInterrupt

    try:
        await run(_cfg(tmp_path, Crash(), fx={"USD": 1.0, "INR": 88.0}))
    except KeyboardInterrupt:
        pass
    assert len(store.peek_deferred(10)) == 2  # not lost on crash
    await run(_cfg(tmp_path, StubRouter(), fx={"USD": 1.0, "INR": 88.0}))
    assert store.peek_deferred(10) == []


async def test_router_deadline_derived_from_budget(tmp_path, monkeypatch):
    _patch_harvest(monkeypatch, [_job(1)])
    seen = []

    class Spy(StubRouter):
        async def structured(self, tier, prompt, schema, deadline=None):
            seen.append(deadline)
            return await super().structured(tier, prompt, schema, deadline)

    await run(_cfg(tmp_path, Spy(), fx={"USD": 1.0, "INR": 88.0}))
    assert seen and seen[0] is not None
    assert RunConfig.__dataclass_fields__["time_budget_s"].default == 1200


async def test_deadline_reached_defers_rest_as_time_budget(tmp_path, monkeypatch):
    from jobhunt.llm.router import DeadlineReached

    _patch_harvest(monkeypatch, [_job(i) for i in range(3)])
    router = FailingRouter({2: DeadlineReached("B")})
    s = await run(_cfg(tmp_path, router, fx={"USD": 1.0, "INR": 88.0}))
    assert s.counts["extracted"] == 1 and s.counts["deferred"] == 2 and s.budget_hit
    assert "time budget" in next((tmp_path / "logs").glob("digest-*.html")).read_text()


async def test_budget_clock_starts_at_top_of_run(tmp_path, monkeypatch):
    _patch_harvest(monkeypatch, [_job(1)])
    ticks = iter([0, 5000, 5000, 5000, 5000, 5000, 5000])
    cfg = replace(
        _cfg(tmp_path, StubRouter(), fx={"USD": 1.0, "INR": 88.0}),
        time_budget_s=1200, clock=lambda: next(ticks),
    )
    s = await run(cfg)
    assert s.budget_hit and s.counts["extracted"] == 0


async def test_rescue_path_extracts_ncr_onsite_ineligible_job(tmp_path, monkeypatch):
    job = _job(1, location="Pune", description="Onsite in our Gurugram office. Python.")
    _patch_harvest(monkeypatch, [job])

    class Gurugram(StubRouter):
        async def structured(self, tier, prompt, schema, deadline=None):
            return JDFacts(
                must_haves=["Python"], nice_to_haves=[], years_min=2, remote_scope="onsite",
                onsite_city="Gurugram", salary_text=None, seniority="mid",
            )

    s = await run(_cfg(tmp_path, Gurugram(), fx={"USD": 1.0, "INR": 88.0}))
    assert s.counts["ineligible"] == 1 and s.counts["extracted"] == 1
    assert [r.eligibility for r in s.top] == [Eligibility.ELIGIBLE]
    assert "Co1" in next((tmp_path / "logs").glob("digest-*.html")).read_text()


async def test_rescue_jobs_queue_after_eligible_and_count_against_max(tmp_path, monkeypatch):
    rescue = _job(1, location="Pune", description="Onsite in our Gurugram office.")
    ok = _job(2)
    bad = _job(3, title="Marketing Manager")
    _patch_harvest(monkeypatch, [rescue, ok, bad])
    s = await run(_cfg(tmp_path, StubRouter(), fx={"USD": 1.0, "INR": 88.0}, max_extract=1))
    # the rescue job is ineligible on regex: it loses the max_extract slot and is dropped, not parked
    assert s.counts["extracted"] == 1 and s.counts["deferred"] == 0
    assert [r.job.id for r in s.ranked_all] == ["j2"]


async def test_empty_redaction_list_warns_but_does_not_fail(tmp_path, monkeypatch):
    monkeypatch.delenv("JOBHUNT_REDACT", raising=False)
    _patch_harvest(monkeypatch, [_job(1)])
    s = await run(_cfg(tmp_path, StubRouter(), fx={"USD": 1.0, "INR": 88.0}))
    assert any("redaction list empty" in w for w in s.warnings)
    assert s.failed_stages == []
    assert "redaction list empty" in next((tmp_path / "logs").glob("digest-*.html")).read_text()


async def test_redact_txt_supplies_redactions_and_suppresses_warning(tmp_path, monkeypatch):
    from jobhunt.pipeline import redaction_secrets

    monkeypatch.delenv("JOBHUNT_REDACT", raising=False)
    (tmp_path / "redact.txt").write_text("Zorp Secret\n\nOther Thing\n")
    assert {"Zorp Secret", "Other Thing"} <= set(redaction_secrets(tmp_path))
    _patch_harvest(monkeypatch, [_job(1)])
    s = await run(_cfg(tmp_path, StubRouter(), fx={"USD": 1.0, "INR": 88.0}))
    assert not any("redaction list empty" in w for w in s.warnings)


def test_daily_workflow_passes_jobhunt_redact():
    text = (ROOT / ".github" / "workflows" / "daily.yml").read_text()
    assert "JOBHUNT_REDACT: ${{ secrets.JOBHUNT_REDACT }}" in text


async def test_digest_lists_prescreened_jobs_when_nothing_extracted(tmp_path, monkeypatch):
    jobs = [_job(i, title=f"Software Engineer {chr(64 + i)}") for i in range(1, 4)]
    _patch_harvest(monkeypatch, jobs)
    s = await run(_cfg(tmp_path, None, fx={"USD": 1.0, "INR": 88.0}, top_n=2))
    assert s.counts["extracted"] == 0 and len(s.prescreened) == 2  # capped at top_n
    html = next((tmp_path / "logs").glob("digest-*.html")).read_text()
    top_part, _, pre_part = html.partition("Pre-screened")
    assert "Co1" not in top_part and "Co2" not in top_part  # never in the Top matches table
    assert "not yet scored" in pre_part
    assert "https://jobs.example.com/" in pre_part and "Remote" in pre_part and "pay_unknown" in pre_part

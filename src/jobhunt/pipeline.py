"""Daily run: requeue, harvest, filter, extract, recheck, fit, rank, digest, record."""

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

from jobhunt.config import load_profile
from jobhunt.db import Store
from jobhunt.eligibility import check, recheck, rescuable
from jobhunt.llm.router import AllModelsFailed, DeadlineReached, Router, TierExhausted
from jobhunt.llm.usage import UsageStore
from jobhunt.models import Eligibility, Job
from jobhunt.notify.email import render_digest, send_digest
from jobhunt.paths import admitted_path, data_dir
from jobhunt.pay import fetch_fx_live, load_fx_fallback
from jobhunt.score import FitResult, JDFacts, extract, fit
from jobhunt.sources import all_sources, harvest
from jobhunt.sources.base import HarvestReport, SourceResult

NO_MODELS_MSG = "no admitted models — run `jobhunt eval --tier B`"


@dataclass
class RunConfig:
    profile_path: Path
    db_path: Path
    models_cfg: Path
    boards_cfg: Path
    dry_run: bool
    max_extract: int = 150
    top_n: int = 25
    data_dir: Path = field(default_factory=data_dir)
    logs_dir: Path = Path("logs")
    router: object | None = None  # injected for tests; skips admitted.json handling
    fx: dict[str, float] | None = None
    time_budget_s: float = 1200
    clock: Callable[[], float] = time.monotonic


@dataclass
class RankedJob:
    job: Job
    eligibility: Eligibility
    reasons: list[str]
    fit: FitResult
    facts: JDFacts
    rank: float

    @property
    def pay_text(self) -> str:
        return self.facts.salary_text or self.job.salary_text or "pay unknown"


@dataclass
class PreScreened:
    job: Job
    eligibility: Eligibility
    reasons: list[str]


@dataclass
class RunSummary:
    per_source: dict[str, SourceResult]
    counts: dict[str, int]
    top: list[RankedJob]
    failed_stages: list[str]
    models_used: list[str] = field(default_factory=list)
    no_models: bool = False
    warnings: list[str] = field(default_factory=list)
    ranked_eligible: int = 0
    ranked_stretch: int = 0
    ranked_all: list[RankedJob] = field(default_factory=list)
    budget_hit: bool = False
    deferred_reasons: dict[str, int] = field(default_factory=dict)
    prescreened: list[PreScreened] = field(default_factory=list)  # deferred this run, not yet scored


def freshness(job: Job, now: datetime) -> float:
    if job.posted_at is None:
        return 0.5
    posted = job.posted_at if job.posted_at.tzinfo else job.posted_at.replace(tzinfo=UTC)
    hours = (now - posted).total_seconds() / 3600
    return 1.0 if hours <= 72 else 0.8 if hours <= 24 * 7 else 0.5


def _string_values(node) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for v in node.values() for s in _string_values(v)]
    if isinstance(node, list):
        return [s for v in node for s in _string_values(v)]
    return []


_PII_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\+\d[\d\s().-]{7,}\d|(?<!\d)\d{5}[ -]?\d{5}(?!\d)")
_COMMON = {
    "yes", "no", "true", "false", "none", "india", "remote", "onsite", "hybrid", "n/a",
    "not applicable", "immediately", "negotiable", "english", "hindi",
}


def _worth_redacting(value: str) -> bool:
    v = value.strip()
    return bool(_PII_RE.search(v)) or (len(v) >= 6 and v.lower() not in _COMMON)


def explicit_redactions(data_dir: Path) -> list[str]:
    """Strings the user listed on purpose: $JOBHUNT_REDACT lines plus <data_dir>/redact.txt."""
    out = [ln.strip() for ln in os.environ.get("JOBHUNT_REDACT", "").splitlines() if ln.strip()]
    path = data_dir / "redact.txt"
    if path.exists():
        out += [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return out


def redaction_secrets(data_dir: Path) -> list[str]:
    out = explicit_redactions(data_dir)
    answers = data_dir / "answers.yaml"
    if answers.exists():
        out += [
            v
            for v in _string_values(yaml.safe_load(answers.read_text(encoding="utf-8")))
            if _worth_redacting(v)
        ]
    for var in ("GMAIL_ADDRESS", "DIGEST_RECIPIENT_EMAIL"):
        if os.environ.get(var):
            out.append(os.environ[var])
    return [s for s in out if s.strip()]


def _admitted(data_dir: Path) -> set[str]:
    path = admitted_path(data_dir)
    try:
        return set(json.loads(path.read_text()).get("B", []))
    except (OSError, ValueError, AttributeError):
        return set()


async def _get_fx(
    store: Store, client: httpx.AsyncClient, warnings: list[str]
) -> dict[str, float]:
    key = f"fx:{datetime.now(UTC).date().isoformat()}"
    cached = store.get_kv(key)
    if cached:
        return json.loads(cached)
    try:
        fx = await fetch_fx_live(client)
    except Exception as e:  # noqa: BLE001 - any fetch failure degrades to older rates
        stale = store.get_latest_kv("fx:")
        warnings.append(f"FX fetch failed ({type(e).__name__}); using " + ("last cached rates" if stale else "fallback rates"))
        return json.loads(stale) if stale else load_fx_fallback()
    store.put_kv(key, json.dumps(fx))
    return fx


def _models_used(log_path: Path, offset: int) -> list[str]:
    if not log_path.exists():
        return []
    used: list[str] = []
    for line in log_path.read_bytes()[offset:].decode(errors="ignore").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("ok") and rec["model"] not in used:
            used.append(rec["model"])
    return used


def _newest_first(jobs: list[Job]) -> list[Job]:
    floor = datetime.min.replace(tzinfo=UTC)

    def key(j: Job) -> datetime:
        p = j.posted_at or floor
        return p if p.tzinfo else p.replace(tzinfo=UTC)

    return sorted(jobs, key=key, reverse=True)


async def run(cfg: RunConfig) -> RunSummary:
    t0 = cfg.clock()  # the time budget covers the whole run, harvest included
    started = datetime.now(UTC)
    cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
    store = Store(cfg.db_path)
    profile = load_profile(cfg.profile_path)
    secrets = redaction_secrets(cfg.data_dir)
    failed: list[str] = []
    warnings: list[str] = []
    if not explicit_redactions(cfg.data_dir):
        warnings.append("redaction list empty — set JOBHUNT_REDACT")
    counts = dict.fromkeys(
        ("fetched", "new", "eligible", "stretch", "ineligible", "extracted", "deferred"), 0
    )

    log_path = cfg.logs_dir / "llm.jsonl"
    log_offset = log_path.stat().st_size if log_path.exists() else 0
    router = cfg.router
    no_models = False
    if router is None:
        admitted = _admitted(cfg.data_dir)
        if admitted:
            try:
                router = Router(
                    cfg.models_cfg,
                    admitted=admitted,
                    usage=UsageStore(cfg.data_dir / "state" / "usage.db"),
                    secrets=secrets,
                    log_path=log_path,
                )
            except Exception as e:  # noqa: BLE001
                failed.append("router")
                warnings.append(f"router setup failed ({type(e).__name__})")
                no_models = True
        else:
            no_models = True

    async with httpx.AsyncClient(follow_redirects=True, timeout=20) as client:
        fx = cfg.fx or await _get_fx(store, client, warnings)

        # 2. harvest
        try:
            boards = yaml.safe_load(cfg.boards_cfg.read_text(encoding="utf-8")) or {}
            report = await harvest(all_sources(boards), client)
        except Exception as e:  # noqa: BLE001
            report = HarvestReport()
            warnings.append(f"harvest crashed ({type(e).__name__})")
    counts["fetched"] = len(report.jobs)
    bad = sorted(n for n, r in report.per_source.items() if r.error)
    harvest_failed = counts["fetched"] == 0 or len(bad) > 0.2 * max(len(report.per_source), 1)
    if harvest_failed:
        failed.append("harvest")
    else:
        warnings += [f"source failed: {n}: {report.per_source[n].error}" for n in bad]

    # 1. re-queue deferred jobs (only once harvest looks healthy)
    requeued_ids = [] if harvest_failed else store.peek_deferred(cfg.max_extract)
    requeued = [j for jid in requeued_ids if (j := store.get_job(jid))]
    store.remove_deferred([jid for jid in requeued_ids if store.get_job(jid) is None])  # orphans

    # 3. upsert (new only)
    new = store.upsert_jobs(report.jobs)
    counts["new"] = len(new)

    # 4. eligibility
    queue: list[Job] = []
    screen: dict[str, tuple[Eligibility, list[str]]] = {}
    deferred_jobs: list[Job] = []
    rescue: list[Job] = []  # ineligible on location only; extraction facts may overturn that
    for job in new:
        verdict, reasons = check(job, profile, fx)
        counts[verdict.value.lower()] += 1
        store.save_score(job.id, verdict, reasons, None, {})
        screen[job.id] = (verdict, reasons)
        if verdict != Eligibility.INELIGIBLE:
            queue.append(job)
        elif rescuable(reasons):
            rescue.append(job)
    for job in requeued:
        verdict, reasons = check(job, profile, fx)
        screen[job.id] = (verdict, reasons)
        if verdict != Eligibility.INELIGIBLE:
            queue.append(job)
        elif rescuable(reasons):
            rescue.append(job)
        else:
            store.remove_deferred([job.id])
    queue = _newest_first(queue) + _newest_first(rescue)
    requeued_set = set(requeued_ids)

    rescue_ids = {j.id for j in rescue}

    def defer_all(jobs: list[Job], reason: str) -> None:
        # Rescue jobs are ineligible on regex; dropping them beats parking thousands for later.
        jobs = [j for j in jobs if j.id not in rescue_ids]
        for j in jobs:
            deferred_jobs.append(j)
            store.defer(j.id, "B", reason)
        counts["deferred"] += len(jobs)
        deferred_reasons[reason] = deferred_reasons.get(reason, 0) + len(jobs)

    # 5. extract
    extracted: list[tuple[Job, JDFacts]] = []
    deferred_reasons: dict[str, int] = {}
    budget_hit = False
    for i, job in enumerate(queue):
        rest = queue[i:]
        elapsed = cfg.clock() - t0
        if router is not None and elapsed >= cfg.time_budget_s:
            budget_hit = True
            defer_all(rest, "time budget")
            break
        if router is None or i >= cfg.max_extract:
            defer_all(rest, NO_MODELS_MSG if router is None else "over max_extract")
            break
        deadline = time.monotonic() + (cfg.time_budget_s - elapsed)
        try:
            extracted.append((job, await extract(job, router, deadline=deadline)))
            if job.id in requeued_set:
                store.remove_deferred([job.id])
        except TierExhausted:
            defer_all(rest, "waiting for quota")
            break
        except DeadlineReached:
            budget_hit = True
            defer_all(rest, "time budget")
            break
        except AllModelsFailed:
            defer_all([job], "all models failed")
        except Exception:  # noqa: BLE001 - one bad extraction must not stop the run
            if "extract" not in failed:
                failed.append("extract")
            defer_all([job], "extraction error")
    counts["extracted"] = len(extracted)

    # 6-8. recheck, fit, rank
    now = datetime.now(UTC)
    ranked: list[RankedJob] = []
    for job, facts in extracted:
        verdict, reasons = recheck(job, facts, profile, fx)
        result = fit(facts, profile)
        store.save_score(job.id, verdict, reasons, result.score, facts.model_dump())
        if verdict == Eligibility.INELIGIBLE:
            continue
        ranked.append(
            RankedJob(job, verdict, reasons, result, facts, result.score * freshness(job, now))
        )
    ranked.sort(key=lambda r: (r.eligibility != Eligibility.ELIGIBLE, -r.rank))
    top = [r for r in ranked if r.eligibility == Eligibility.ELIGIBLE][: cfg.top_n] + [
        r for r in ranked if r.eligibility == Eligibility.STRETCH
    ][: cfg.top_n]

    prescreened = [
        PreScreened(j, *screen[j.id])
        for want in (Eligibility.ELIGIBLE, Eligibility.STRETCH)
        for j in _newest_first([j for j in deferred_jobs if screen[j.id][0] == want])[: cfg.top_n]
    ]

    summary = RunSummary(
        per_source=report.per_source,
        counts=counts,
        top=top,
        failed_stages=failed,
        models_used=_models_used(log_path, log_offset),
        no_models=no_models,
        warnings=warnings,
        ranked_eligible=sum(r.eligibility == Eligibility.ELIGIBLE for r in ranked),
        ranked_stretch=sum(r.eligibility == Eligibility.STRETCH for r in ranked),
        ranked_all=ranked,
        budget_hit=budget_hit,
        deferred_reasons=deferred_reasons,
        prescreened=prescreened,
    )

    # 9. digest (always saved to logs/; emailed unless dry run)
    html = render_digest(summary, secrets)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    (cfg.logs_dir / f"digest-{now.date().isoformat()}.html").write_text(html, encoding="utf-8")
    if not cfg.dry_run:
        user = os.environ.get("GMAIL_ADDRESS")
        pw = os.environ.get("GMAIL_APP_PASSWORD")
        to = os.environ.get("DIGEST_RECIPIENT_EMAIL")
        try:
            if not (user and pw and to):
                raise RuntimeError("missing GMAIL_ADDRESS / GMAIL_APP_PASSWORD / DIGEST_RECIPIENT_EMAIL")
            send_digest(summary, user, pw, to, html=html)
        except Exception as e:  # noqa: BLE001
            print(f"notify failed: {type(e).__name__}")
            failed.append("notify")

    # 10. record
    store.record_run(
        started,
        datetime.now(UTC),
        "failed" if failed else "ok",
        {
            "counts": counts,
            "failed_stages": failed,
            "per_source": {n: r.count for n, r in report.per_source.items()},
        },
    )
    return summary

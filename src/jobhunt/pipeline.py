"""Daily run: requeue, harvest, filter, extract, recheck, fit, rank, digest, record."""

import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

from jobhunt.config import load_profile
from jobhunt.db import Store
from jobhunt.eligibility import check, recheck
from jobhunt.llm.router import Router, TierExhausted
from jobhunt.llm.usage import UsageStore
from jobhunt.models import Eligibility, Job
from jobhunt.notify.email import render_digest, send_digest
from jobhunt.pay import fetch_fx
from jobhunt.score import FitResult, JDFacts, extract, fit
from jobhunt.sources import all_sources, harvest
from jobhunt.sources.base import SourceResult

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
    data_dir: Path = Path("data-private")
    logs_dir: Path = Path("logs")
    router: object | None = None  # injected for tests; skips admitted.json handling
    fx: dict[str, float] | None = None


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
class RunSummary:
    per_source: dict[str, SourceResult]
    counts: dict[str, int]
    top: list[RankedJob]
    failed_stages: list[str]
    models_used: list[str] = field(default_factory=list)
    no_models: bool = False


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


def redaction_secrets(data_dir: Path) -> list[str]:
    out = [ln.strip() for ln in os.environ.get("JOBHUNT_REDACT", "").splitlines() if ln.strip()]
    answers = data_dir / "answers.yaml"
    if answers.exists():
        out += _string_values(yaml.safe_load(answers.read_text(encoding="utf-8")))
    for var in ("GMAIL_ADDRESS", "DIGEST_RECIPIENT_EMAIL"):
        if os.environ.get(var):
            out.append(os.environ[var])
    return [s for s in out if s.strip()]


def _admitted(data_dir: Path) -> set[str]:
    path = data_dir / "state" / "admitted.json"
    try:
        return set(json.loads(path.read_text()).get("B", []))
    except (OSError, ValueError, AttributeError):
        return set()


async def _get_fx(store: Store, client: httpx.AsyncClient) -> dict[str, float]:
    key = f"fx:{datetime.now(UTC).date().isoformat()}"
    cached = store.get_kv(key)
    if cached:
        return json.loads(cached)
    fx = await fetch_fx(client)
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
    started = datetime.now(UTC)
    cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
    store = Store(cfg.db_path)
    profile = load_profile(cfg.profile_path)
    secrets = redaction_secrets(cfg.data_dir)
    failed: list[str] = []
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
            router = Router(
                cfg.models_cfg,
                admitted=admitted,
                usage=UsageStore(cfg.data_dir / "state" / "usage.db"),
                secrets=secrets,
                log_path=log_path,
            )
        else:
            no_models = True

    async with httpx.AsyncClient(follow_redirects=True, timeout=20) as client:
        fx = cfg.fx or await _get_fx(store, client)

        # 1. re-queue deferred jobs
        requeued = [
            j for jid in store.pop_deferred(cfg.max_extract) if (j := store.get_job(jid))
        ]

        # 2. harvest
        boards = yaml.safe_load(cfg.boards_cfg.read_text(encoding="utf-8")) or {}
        report = await harvest(all_sources(boards), client)
    counts["fetched"] = len(report.jobs)
    if any(r.error for r in report.per_source.values()):
        failed.append("harvest")

    # 3. upsert (new only)
    new = store.upsert_jobs(report.jobs)
    counts["new"] = len(new)

    # 4. eligibility
    queue: list[Job] = []
    for job in new:
        verdict, reasons = check(job, profile, fx)
        counts[verdict.value.lower()] += 1
        store.save_score(job.id, verdict, reasons, None, {})
        if verdict != Eligibility.INELIGIBLE:
            queue.append(job)
    for job in requeued:
        if check(job, profile, fx)[0] != Eligibility.INELIGIBLE:
            queue.append(job)
    queue = _newest_first(queue)

    # 5. extract
    extracted: list[tuple[Job, JDFacts]] = []
    for i, job in enumerate(queue):
        rest = queue[i:]
        if router is None or i >= cfg.max_extract:
            reason = NO_MODELS_MSG if router is None else "over max_extract"
            for j in rest:
                store.defer(j.id, "B", reason)
            counts["deferred"] += len(rest)
            break
        try:
            extracted.append((job, await extract(job, router)))
        except TierExhausted:
            for j in rest:
                store.defer(j.id, "B", "tier exhausted")
            counts["deferred"] += len(rest)
            break
        except Exception:  # noqa: BLE001 - one bad extraction must not stop the run
            if "extract" not in failed:
                failed.append("extract")
            store.defer(job.id, "B", "extraction error")
            counts["deferred"] += 1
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

    summary = RunSummary(
        per_source=report.per_source,
        counts=counts,
        top=top,
        failed_stages=failed,
        models_used=_models_used(log_path, log_offset),
        no_models=no_models,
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
            print(f"notify failed: {type(e).__name__}: {e}")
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

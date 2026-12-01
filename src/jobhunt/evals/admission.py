"""Model admission eval: a model enters a tier only if it passes on the gold JDs.

Usage: uv run python -m jobhunt.evals.admission --tier B   (needs API keys in env)
"""

import argparse
import asyncio
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

from jobhunt.llm.router import (
    AllModelsFailed,
    DeadlineReached,
    Router,
    TierExhausted,
    model_usable,
)
from jobhunt.llm.usage import UsageStore
from jobhunt.models import Job
from jobhunt.paths import admitted_path, data_dir
from jobhunt.score import JDFacts, extract, normalize_skill

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLD_DIR = REPO_ROOT / "evals" / "gold"
MODELS_CFG = REPO_ROOT / "config" / "models.yaml"
MIN_ACCURACY = 0.90
MIN_RECALL = 0.80
# Per-JD wall-clock allowance; the model's cap is this times the number of gold JDs.
# Reasoning models answer in 20-60 s, so a flat 5-minute cap cut valid models off mid-run.
PER_JD_CAP_S = 90.0
DEFAULT_LIMIT = 20


class AdmissionResult(BaseModel):
    json_valid_rate: float = 0.0
    field_accuracy: float = 0.0
    admitted: bool = False
    skipped: bool = False
    inconclusive: bool = False  # quota hit: neither admitted nor rejected
    note: str | None = None


def load_gold(gold_dir: Path = GOLD_DIR) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(gold_dir.glob("jd_*.json"))]


def must_have_recall(got: list[str], gold: list[str]) -> float:
    if not gold:  # no explicit requirements: pass only if the model invents at most one
        return 1.0 if len(got) <= 1 else 0.0
    have = {normalize_skill(g) for g in got}
    return sum(normalize_skill(g) in have for g in gold) / len(gold)


def score_facts(got: JDFacts, gold: JDFacts) -> float:
    checks = [
        got.remote_scope == gold.remote_scope,
        got.years_min == gold.years_min,  # None == None passes
        got.seniority == gold.seniority,
        must_have_recall(got.must_haves, gold.must_haves) >= MIN_RECALL,
    ]
    return sum(checks) / len(checks)


def _job(rec: dict) -> Job:
    return Job(
        id=rec["source_url"],
        source="gold",
        company=rec["company"],
        title=rec["title"],
        url=rec["source_url"],
        location="",
        description=rec["description"],
    )


async def evaluate(
    router,
    gold: list[dict],
    *,
    time_cap: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> AdmissionResult:
    """Run extract() over every gold JD with this router; score validity and accuracy."""
    if time_cap is None:
        time_cap = PER_JD_CAP_S * len(gold)
    valid, acc = 0, 0.0
    errors: list[str] = []
    stop: str | None = None  # why the eval is inconclusive
    start = clock()
    for rec in gold:
        if clock() - start >= time_cap:
            stop = "time cap"
            break
        try:
            got = await extract(
                _job(rec),
                router,
                deadline=time.monotonic() + max(time_cap - (clock() - start), 0),
            )
        except DeadlineReached:
            stop = "time cap"
            break
        except TierExhausted as e:
            stop = getattr(e, "reason", None) or "quota hit"
            errors.append(f"{stop}: {e}")
            break
        except AllModelsFailed as e:
            if getattr(e, "reason", None):
                stop = e.reason
                errors.append(f"{e.reason}: {e}")
                break
            errors.append(f"{type(e).__name__}: {e}")
            continue
        except Exception as e:  # noqa: BLE001 - no valid structured output counts as invalid
            errors.append(f"{type(e).__name__}: {e}")
            continue
        valid += 1
        acc += score_facts(got, JDFacts(**rec["gold"]))
    n = len(gold) or 1
    rate, accuracy = valid / n, acc / n
    note = "; ".join(sorted(set(errors))[:3]) or None
    if stop:
        return AdmissionResult(
            json_valid_rate=rate,
            field_accuracy=accuracy,
            inconclusive=True,
            note=f"inconclusive ({stop}): {note}" if note else f"inconclusive ({stop})",
        )
    return AdmissionResult(
        json_valid_rate=rate,
        field_accuracy=accuracy,
        admitted=rate == 1.0 and accuracy >= MIN_ACCURACY,
        note=note,
    )


def _default_factory(models_cfg: Path, admitted: set[str]) -> Router:
    return Router(
        models_cfg,
        admitted=admitted,
        usage=UsageStore(data_dir() / "state" / "usage.db"),
    )


def _write_state(out_path: Path, tier: str, cfg_ids: list[str], results: dict) -> None:
    prev = json.loads(out_path.read_text()) if out_path.exists() else {}
    prior_admitted = prev.get(tier, [])
    state = {
        "A": prev.get("A", []),
        "B": prev.get("B", []),
        "results": prev.get("results", {}),
        "evaluated_at": datetime.now(UTC).isoformat(),
    }
    # skipped / inconclusive / not-yet-evaluated models keep their prior status and record
    state[tier] = [
        mid
        for mid in cfg_ids
        if (
            mid in prior_admitted
            if mid not in results or results[mid].skipped or results[mid].inconclusive
            else results[mid].admitted
        )
    ]
    for mid, r in results.items():
        if (r.skipped or r.inconclusive) and mid in state["results"]:
            continue
        state["results"][mid] = r.model_dump()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(state, indent=2))


async def run_admission(
    router_cfg: Path,
    tier: str,
    *,
    gold_dir: Path = GOLD_DIR,
    out_path: Path | None = None,
    router_factory: Callable[[Path, set[str]], object] = _default_factory,
    limit: int = DEFAULT_LIMIT,
    time_cap: float | None = None,
    models: set[str] | None = None,
) -> dict[str, AdmissionResult]:
    """Evaluate every model of the tier, or only `models` (others keep their prior status)."""
    out_path = out_path or admitted_path()
    cfg = yaml.safe_load(Path(router_cfg).read_text())
    full = load_gold(gold_dir)
    gold = full[:limit]
    partial = len(gold) < len(full)
    cfg_ids = [m["id"] for m in cfg[tier]]
    results: dict[str, AdmissionResult] = {}
    for m in cfg[tier]:
        mid = m["id"]
        if models is not None and mid not in models:
            continue
        if not model_usable(m):
            results[mid] = AdmissionResult(
                skipped=True, note=f"{m.get('key_env') or m.get('transport')} unavailable"
            )
        else:
            r = await evaluate(
                router_factory(Path(router_cfg), {mid}), gold, time_cap=time_cap
            )
            if partial:  # the admission decision needs the full gold set
                r = r.model_copy(
                    update={
                        "admitted": False,
                        "inconclusive": True,
                        "note": f"partial run (--limit {limit} of {len(full)}): never admitted"
                        + (f"; {r.note}" if r.note else ""),
                    }
                )
            results[mid] = r
        _write_state(out_path, tier, cfg_ids, results)
    return results


def _print_table(results: dict[str, AdmissionResult]) -> None:
    print(f"{'model':60} {'valid':>6} {'acc':>6}  verdict")
    for mid, r in results.items():
        if r.skipped:
            verdict = f"SKIPPED ({r.note})"
        elif r.inconclusive:
            verdict = "INCONCLUSIVE"
        else:
            verdict = "ADMITTED" if r.admitted else "REJECTED"
        print(f"{mid:60} {r.json_valid_rate:6.2f} {r.field_accuracy:6.2f}  {verdict}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier", required=True, choices=["A", "B"])
    ap.add_argument("--config", type=Path, default=MODELS_CFG)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    ap.add_argument("--model", action="append", default=None, help="evaluate only this model id")
    args = ap.parse_args(argv)
    out = args.out or admitted_path()
    models = set(args.model) if args.model else None
    if models:
        known = {m["id"] for m in yaml.safe_load(args.config.read_text())[args.tier]}
        if unknown := models - known:
            ap.error(f"not in tier {args.tier}: {', '.join(sorted(unknown))}")
    _print_table(
        asyncio.run(
            run_admission(
                args.config, args.tier, out_path=out, limit=args.limit, models=models
            )
        )
    )
    admitted = json.loads(out.read_text()).get(args.tier, [])
    if not admitted:
        print(f"no admitted models in tier {args.tier}")
    return 0 if admitted else 1


if __name__ == "__main__":
    raise SystemExit(main())

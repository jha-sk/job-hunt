"""Model admission eval: a model enters a tier only if it passes on the gold JDs.

Usage: uv run python -m jobhunt.evals.admission --tier B   (needs API keys in env)
"""

import argparse
import asyncio
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

from jobhunt.llm.router import Router, TierExhausted
from jobhunt.models import Job
from jobhunt.paths import admitted_path
from jobhunt.score import JDFacts, extract, normalize_skill

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLD_DIR = REPO_ROOT / "evals" / "gold"
MODELS_CFG = REPO_ROOT / "config" / "models.yaml"
MIN_ACCURACY = 0.90
MIN_RECALL = 0.80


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


async def evaluate(router, gold: list[dict]) -> AdmissionResult:
    """Run extract() over every gold JD with this router; score validity and accuracy."""
    valid, acc = 0, 0.0
    errors: list[str] = []
    exhausted = False
    for rec in gold:
        try:
            got = await extract(_job(rec), router)
        except TierExhausted as e:
            exhausted = True
            errors.append(f"exhausted: {e}")
            continue
        except Exception as e:  # noqa: BLE001 - no valid structured output counts as invalid
            errors.append(f"{type(e).__name__}: {e}")
            continue
        valid += 1
        acc += score_facts(got, JDFacts(**rec["gold"]))
    n = len(gold) or 1
    rate, accuracy = valid / n, acc / n
    note = "; ".join(sorted(set(errors))[:3]) or None
    if exhausted:
        return AdmissionResult(
            json_valid_rate=rate,
            field_accuracy=accuracy,
            inconclusive=True,
            note=f"inconclusive (quota hit): {note}",
        )
    return AdmissionResult(
        json_valid_rate=rate,
        field_accuracy=accuracy,
        admitted=rate == 1.0 and accuracy >= MIN_ACCURACY,
        note=note,
    )


def _default_factory(models_cfg: Path, admitted: set[str]) -> Router:
    return Router(models_cfg, admitted=admitted)


async def run_admission(
    router_cfg: Path,
    tier: str,
    *,
    gold_dir: Path = GOLD_DIR,
    out_path: Path | None = None,
    router_factory: Callable[[Path, set[str]], object] = _default_factory,
) -> dict[str, AdmissionResult]:
    out_path = out_path or admitted_path()
    cfg = yaml.safe_load(Path(router_cfg).read_text())
    gold = load_gold(gold_dir)
    results: dict[str, AdmissionResult] = {}
    for m in cfg[tier]:
        mid = m["id"]
        if not os.environ.get(m.get("key_env", "")):
            results[mid] = AdmissionResult(
                skipped=True, note=f"{m.get('key_env')} unset"
            )
            continue
        results[mid] = await evaluate(router_factory(Path(router_cfg), {mid}), gold)

    prev = json.loads(out_path.read_text()) if out_path.exists() else {}
    prior_admitted = prev.get(tier, [])
    state = {
        "A": prev.get("A", []),
        "B": prev.get("B", []),
        "results": prev.get("results", {}),
        "evaluated_at": datetime.now(UTC).isoformat(),
    }
    # skipped / inconclusive models keep their prior status and prior result record
    state[tier] = [
        mid
        for mid, r in results.items()
        if (mid in prior_admitted if (r.skipped or r.inconclusive) else r.admitted)
    ]
    for mid, r in results.items():
        if (r.skipped or r.inconclusive) and mid in state["results"]:
            continue
        state["results"][mid] = r.model_dump()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(state, indent=2))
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
    args = ap.parse_args(argv)
    out = args.out or admitted_path()
    _print_table(asyncio.run(run_admission(args.config, args.tier, out_path=out)))
    admitted = json.loads(out.read_text()).get(args.tier, [])
    if not admitted:
        print(f"no admitted models in tier {args.tier}")
    return 0 if admitted else 1


if __name__ == "__main__":
    raise SystemExit(main())

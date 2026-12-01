import argparse
import asyncio
import os
import sys
from pathlib import Path

from jobhunt import paths
from jobhunt.config import save_run_constraints

REPO_ROOT = Path(__file__).resolve().parents[2]


def is_dry_run(flag: bool) -> bool:
    return flag or os.environ.get("JOBHUNT_DRY_RUN", "").lower() in ("1", "true", "yes")


def exit_code(summary) -> int:
    return 1 if summary.failed_stages else 0


def _ask(prompt: str, default: float) -> float:
    raw = input(f"{prompt} [{default:g}]: ").strip()
    return float(raw) if raw else default


def _print_summary(s) -> None:
    for name, r in sorted(s.per_source.items()):
        print(f"  {name:28} {r.count:5d}" + (f"  ERROR {r.error}" if r.error else ""))
    print("counts:", s.counts)
    print("top:", len(s.top), "| models:", ", ".join(s.models_used) or "none")
    if s.no_models:
        print("no admitted models — run `jobhunt eval --tier B`")
    if s.failed_stages:
        print("FAILED stages:", ", ".join(s.failed_stages))


def _run(args) -> int:
    from jobhunt.config import load_profile
    from jobhunt.pipeline import RunConfig, run

    data_dir = paths.data_dir()
    profile = data_dir / "profile.yaml"
    if not profile.exists():
        profile = REPO_ROOT / "config" / "profile.example.yaml"
        print(f"WARNING: {data_dir / 'profile.yaml'} missing; using the EXAMPLE profile", file=sys.stderr)
    elif sys.stdin.isatty() and not args.non_interactive:
        cur = load_profile(profile)
        inr = _ask("Minimum fixed CTC (LPA)", cur.floor_inr_lpa)
        usd = _ask("Minimum remote USD/yr", cur.floor_usd)
        save_run_constraints(profile, inr, usd)
    state = data_dir / "state"
    state.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig(
        profile_path=profile,
        db_path=state / "jobhunt.db",
        models_cfg=REPO_ROOT / "config" / "models.yaml",
        boards_cfg=REPO_ROOT / "config" / "boards.yaml",
        dry_run=is_dry_run(args.dry_run),
        data_dir=data_dir,
        max_extract=args.max_extract,
    )
    summary = asyncio.run(run(cfg))
    _print_summary(summary)
    return exit_code(summary)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jobhunt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--non-interactive", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--max-extract", type=int, default=150)
    e = sub.add_parser("eval")
    e.add_argument("--tier", required=True, choices=["A", "B"])
    e.add_argument("--limit", type=int, default=20)
    e.add_argument("--model", action="append", default=[], help="evaluate only this model id")
    args = ap.parse_args(argv)
    if args.cmd == "eval":
        from jobhunt.evals import admission

        argv = ["--tier", args.tier, "--limit", str(args.limit)]
        for mid in args.model:
            argv += ["--model", mid]
        return admission.main(argv)
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())

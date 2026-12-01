"""One-off: verify every slug in config/boards.yaml is live (HTTP 200 and >= 1 job).

Usage: uv run python scripts/check_boards.py [--prune]
--prune rewrites config/boards.yaml keeping only live slugs.
"""

import asyncio
import sys
from pathlib import Path

import httpx
import yaml

from jobhunt.sources.base import USER_AGENT

BOARDS = Path(__file__).resolve().parent.parent / "config" / "boards.yaml"
URLS = {
    "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{}/jobs",
    "lever": "https://api.lever.co/v0/postings/{}?mode=json",
    "ashby": "https://api.ashbyhq.com/posting-api/job-board/{}",
}


def count(kind: str, data) -> int:
    return len(data) if kind == "lever" else len(data.get("jobs", []))


async def check(client, sem, kind, slug):
    async with sem:
        try:
            r = await client.get(URLS[kind].format(slug), headers={"User-Agent": USER_AGENT})
            n = count(kind, r.json()) if r.status_code == 200 else 0
            return kind, slug, r.status_code, n
        except Exception as e:  # noqa: BLE001
            return kind, slug, type(e).__name__, 0


async def main(prune: bool) -> None:
    boards = yaml.safe_load(BOARDS.read_text())
    sem = asyncio.Semaphore(8)
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        results = await asyncio.gather(
            *(check(client, sem, k, s) for k, slugs in boards.items() for s in slugs)
        )
    live: dict[str, list[str]] = {k: [] for k in boards}
    for kind, slug, status, n in results:
        ok = status == 200 and n >= 1
        print(f"{kind:10} {slug:28} {status!s:6} {n:5} {'OK' if ok else 'DROP'}")
        if ok:
            live[kind].append(slug)
    print(f"live: {sum(map(len, live.values()))} / {len(results)}")
    if prune:
        BOARDS.write_text(yaml.safe_dump(live, sort_keys=False))


if __name__ == "__main__":
    asyncio.run(main("--prune" in sys.argv))

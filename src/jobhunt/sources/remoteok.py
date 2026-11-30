import httpx

from jobhunt.models import Job
from jobhunt.sources.base import BROWSER_UA, from_epoch, get, make_job, strip_html

NAME = "remoteok"


def parse(data: list) -> list[Job]:
    jobs = []
    for j in data:
        if not j.get("position"):  # first element is the legal notice
            continue
        lo, hi = int(j.get("salary_min") or 0), int(j.get("salary_max") or 0)
        jobs.append(
            make_job(
                NAME,
                company=j.get("company") or "",
                title=j["position"],
                url=j.get("url") or j["apply_url"],
                location=j.get("location") or "",
                remote=True,
                description=strip_html(j.get("description")),
                posted_at=from_epoch(j.get("epoch")),
                salary_text=f"USD {lo}-{hi}" if hi else None,
            )
        )
    return jobs


class RemoteOK:
    name = NAME

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]:
        r = await get(client, "https://remoteok.com/api", ua=BROWSER_UA)
        return parse(r.json())

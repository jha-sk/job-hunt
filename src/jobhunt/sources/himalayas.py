import httpx

from jobhunt.models import Job
from jobhunt.sources.base import from_epoch, get, make_job, strip_html

NAME = "himalayas"


def parse(data: dict) -> list[Job]:
    jobs = []
    for j in data.get("jobs", []):
        locs = j.get("locationRestrictions") or []
        lo, hi = j.get("minSalary"), j.get("maxSalary")
        salary = (
            f"{j.get('currency', '')} {lo}-{hi} {j.get('salaryPeriod', '')}".strip()
            if lo or hi
            else None
        )
        jobs.append(
            make_job(
                NAME,
                company=j["companyName"],
                title=j["title"],
                url=j.get("applicationLink") or j["guid"],
                location=", ".join(locs) if isinstance(locs, list) else str(locs),
                remote=True,
                description=strip_html(j.get("description") or j.get("excerpt")),
                posted_at=from_epoch(j.get("pubDate")),
                salary_text=salary,
            )
        )
    return jobs


class Himalayas:
    name = NAME

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]:
        r = await get(client, "https://himalayas.app/jobs/api")
        return parse(r.json())

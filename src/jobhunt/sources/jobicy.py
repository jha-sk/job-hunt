import httpx

from jobhunt.models import Job
from jobhunt.sources.base import collect, from_iso, get, make_job, strip_html

NAME = "jobicy"


def parse(data: dict) -> list[Job]:
    def _one(j):
        geo = j.get("jobGeo") or ""
        return make_job(
            NAME,
            company=j["companyName"],
            title=j["jobTitle"],
            url=j["url"],
            location=", ".join(geo) if isinstance(geo, list) else geo,
            remote=True,
            description=strip_html(j.get("jobDescription") or j.get("jobExcerpt")),
            posted_at=from_iso(j.get("pubDate")),
        )

    return collect(data.get("jobs", []), _one)


class Jobicy:
    name = NAME

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]:
        r = await get(client, "https://jobicy.com/api/jobs")
        return parse(r.json())

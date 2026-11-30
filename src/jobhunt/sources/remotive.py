import httpx

from jobhunt.models import Job
from jobhunt.sources.base import collect, from_iso, get, make_job, strip_html

NAME = "remotive"


def parse(data: dict) -> list[Job]:
    def _one(j):
        return make_job(
            NAME,
            company=j["company_name"],
            title=j["title"],
            url=j["url"],
            location=j.get("candidate_required_location") or "",
            remote=True,
            description=strip_html(j.get("description")),
            posted_at=from_iso(j.get("publication_date")),
            salary_text=j.get("salary") or None,
        )

    return collect(data.get("jobs", []), _one)


class Remotive:
    name = NAME

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]:
        r = await get(
            client, "https://remotive.com/api/remote-jobs?category=software-dev"
        )
        return parse(r.json())

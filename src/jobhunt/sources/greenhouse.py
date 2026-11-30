import httpx

from jobhunt.models import Job
from jobhunt.sources.base import collect, from_iso, get, make_job, strip_html

NAME = "greenhouse"


def parse(data: dict, slug: str) -> list[Job]:
    def _one(j):
        loc = (j.get("location") or {}).get("name", "")
        return make_job(
            NAME,
            company=j.get("company_name") or slug,
            title=j["title"],
            url=j["absolute_url"],
            location=loc,
            remote=True if "remote" in loc.lower() else None,
            description=strip_html(j.get("content")),
            posted_at=from_iso(j.get("first_published") or j.get("updated_at")),
        )

    return collect(data.get("jobs", []), _one)


class Greenhouse:
    def __init__(self, slug: str):
        self.slug = slug
        self.name = f"{NAME}:{slug}"

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]:
        r = await get(
            client,
            f"https://boards-api.greenhouse.io/v1/boards/{self.slug}/jobs?content=true",
        )
        return parse(r.json(), self.slug)

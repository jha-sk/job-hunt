import httpx

from jobhunt.models import Job
from jobhunt.sources.base import collect, from_iso, get, make_job, strip_html

NAME = "ashby"


def parse(data: dict, slug: str) -> list[Job]:
    def _one(j):
        if j.get("isListed") is False:
            return None
        comp = j.get("compensation") or {}
        return make_job(
            NAME,
            company=slug,
            title=j["title"],
            url=j["jobUrl"],
            location=j.get("location") or "",
            remote=j.get("isRemote"),
            description=j.get("descriptionPlain")
            or strip_html(j.get("descriptionHtml")),
            posted_at=from_iso(j.get("publishedAt")),
            salary_text=comp.get("compensationTierSummary"),
        )

    return collect(data.get("jobs", []), _one)


class Ashby:
    def __init__(self, slug: str):
        self.slug = slug
        self.name = f"{NAME}:{slug}"

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]:
        r = await get(
            client,
            f"https://api.ashbyhq.com/posting-api/job-board/{self.slug}?includeCompensation=true",
        )
        return parse(r.json(), self.slug)

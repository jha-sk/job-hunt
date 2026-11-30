import httpx

from jobhunt.models import Job
from jobhunt.sources.base import from_epoch, get, make_job, strip_html

NAME = "lever"


def parse(data: list, slug: str) -> list[Job]:
    jobs = []
    for j in data:
        parts = [
            j.get("descriptionPlain") or "",
            *(f"{x.get('text', '')}\n{x.get('content', '')}" for x in j.get("lists", [])),
            j.get("additionalPlain") or "",
        ]
        desc = "\n\n".join(p for p in (strip_html(p) for p in parts) if p)
        sal = j.get("salaryRange")
        salary = (
            f"{sal.get('currency', '')} {sal.get('min', '')}-{sal.get('max', '')}".strip()
            if sal
            else None
        )
        wt = j.get("workplaceType")
        jobs.append(
            make_job(
                NAME,
                company=slug,
                title=j["text"],
                url=j["hostedUrl"],
                location=(j.get("categories") or {}).get("location") or "",
                remote=(wt == "remote") if wt else None,
                description=desc,
                posted_at=from_epoch(j["createdAt"] / 1000) if j.get("createdAt") else None,
                salary_text=salary,
            )
        )
    return jobs


class Lever:
    def __init__(self, slug: str):
        self.slug = slug
        self.name = f"{NAME}:{slug}"

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]:
        r = await get(client, f"https://api.lever.co/v0/postings/{self.slug}?mode=json")
        return parse(r.json(), self.slug)

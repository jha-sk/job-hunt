import httpx

from jobhunt.models import Job
from jobhunt.sources.base import from_iso, get, make_job, strip_html

NAME = "hn"
SEARCH = "https://hn.algolia.com/api/v1/search_by_date?tags=story,author_whoishiring"
ITEM = "https://hn.algolia.com/api/v1/items/{id}"


def latest_thread_id(data: dict) -> str | None:
    for hit in data.get("hits", []):
        if "who is hiring" in (hit.get("title") or "").lower():
            return str(hit["objectID"])
    return None


def parse(data: dict) -> list[Job]:
    jobs = []
    for c in data.get("children", []):
        text = strip_html(c.get("text"))
        first = text.split("\n", 1)[0]
        if "|" not in first:
            continue
        fields = [f.strip() for f in first.split("|")]
        company = fields[0]
        if not company:
            continue
        title = fields[1] if len(fields) > 1 and fields[1] else first
        location = fields[2] if len(fields) > 2 else ""
        jobs.append(
            make_job(
                NAME,
                company=company,
                title=title,
                url=f"https://news.ycombinator.com/item?id={c['id']}",
                location=location,
                remote=True if "remote" in first.lower() else None,
                description=text,
                posted_at=from_iso(c.get("created_at")),
            )
        )
    return jobs


class HackerNews:
    name = NAME

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]:
        tid = latest_thread_id((await get(client, SEARCH)).json())
        if tid is None:
            raise RuntimeError("no 'Who is hiring' thread found")
        return parse((await get(client, ITEM.format(id=tid))).json())

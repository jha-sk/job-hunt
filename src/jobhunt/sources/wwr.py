import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import httpx

from jobhunt.models import Job
from jobhunt.sources.base import get, make_job, strip_html

NAME = "wwr"


def parse(xml_text: str) -> list[Job]:
    jobs = []
    for item in ET.fromstring(xml_text).iter("item"):
        raw = item.findtext("title") or ""
        company, sep, title = raw.partition(": ")
        if not sep:
            company, title = "", raw
        try:
            posted = parsedate_to_datetime(item.findtext("pubDate") or "")
        except (TypeError, ValueError):
            posted = None
        jobs.append(
            make_job(
                NAME,
                company=company,
                title=title,
                url=item.findtext("link") or item.findtext("guid") or "",
                location=item.findtext("region") or "",
                remote=True,
                description=strip_html(item.findtext("description")),
                posted_at=posted,
            )
        )
    return jobs


class WeWorkRemotely:
    name = NAME

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]:
        r = await get(client, "https://weworkremotely.com/categories/remote-programming-jobs.rss")
        return parse(r.text)

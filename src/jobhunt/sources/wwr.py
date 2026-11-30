import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import httpx

from jobhunt.models import Job
from jobhunt.sources.base import collect, get, make_job, strip_html

NAME = "wwr"


def parse(xml_text: str) -> list[Job]:
    channel = ET.fromstring(xml_text)
    fallback = (channel.findtext("channel/title") or "").strip() or "Unknown"

    def _one(item):
        url = item.findtext("link") or item.findtext("guid") or ""
        if not url:
            return None
        raw = item.findtext("title") or ""
        company, sep, title = raw.partition(": ")
        if not sep:
            company, title = "", raw
        company = company.strip() or (item.findtext("author") or "").strip() or fallback
        title = title.strip()
        try:
            posted = parsedate_to_datetime(item.findtext("pubDate") or "")
        except (TypeError, ValueError):
            posted = None
        return make_job(
            NAME,
            company=company,
            title=title,
            url=url,
            location=item.findtext("region") or "",
            remote=True,
            description=strip_html(item.findtext("description")),
            posted_at=posted,
        )

    return collect(channel.iter("item"), _one)


class WeWorkRemotely:
    name = NAME

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]:
        r = await get(
            client, "https://weworkremotely.com/categories/remote-programming-jobs.rss"
        )
        return parse(r.text)

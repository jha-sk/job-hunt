import asyncio
import hashlib
import html
import re
import weakref
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from jobhunt.models import Job

USER_AGENT = "jobhunt/0.1 (+https://github.com/jha-sk/job-hunt)"
BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0 Safari/537.36"
)
TIMEOUT = 20.0
PER_HOST_LIMIT = 8


class Source(Protocol):
    name: str

    async def fetch(self, client: httpx.AsyncClient) -> list[Job]: ...


@dataclass
class SourceResult:
    count: int = 0
    error: str | None = None
    skipped: int = 0  # malformed items dropped by the adapter


class JobList(list):
    """list[Job] that also records how many malformed items were skipped."""

    skipped: int = 0


def collect(items, build) -> JobList:
    """Build a Job per item; a malformed item is skipped (and counted), not fatal."""
    out = JobList()
    for item in items:
        try:
            job = build(item)
        except Exception:  # noqa: BLE001 - isolate one bad item from the rest
            out.skipped += 1
            continue
        if job is None:
            continue
        out.append(job)
    return out


@dataclass
class HarvestReport:
    jobs: list[Job] = field(default_factory=list)
    per_source: dict[str, SourceResult] = field(default_factory=dict)


def make_id(source: str, url: str) -> str:
    return hashlib.sha1((source + url).encode()).hexdigest()


_BLOCK = {"p", "br", "li", "div", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "ul", "ol"}


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def strip_html(text: str | None) -> str:
    """HTML (possibly entity-escaped, as Greenhouse returns it) to plain text."""
    if not text:
        return ""
    if "&lt;" in text and "<" not in text:
        text = html.unescape(text)
    p = _Text()
    p.feed(text)
    p.close()
    out = "".join(p.parts).replace("\xa0", " ")
    lines = (re.sub(r"[ \t]+", " ", ln).strip() for ln in out.splitlines())
    return "\n".join(ln for ln in lines if ln)


def make_job(
    source: str,
    *,
    company: str,
    title: str,
    url: str,
    location: str = "",
    remote: bool | None = None,
    description: str = "",
    posted_at: datetime | None = None,
    salary_text: str | None = None,
) -> Job:
    return Job(
        id=make_id(source, url),
        source=source,
        company=company.strip(),
        title=title.strip(),
        url=url,
        location=(location or "").strip(),
        remote=remote,
        description=description,
        posted_at=posted_at,
        salary_text=salary_text or None,
    )


def from_epoch(value: Any) -> datetime | None:
    try:
        return datetime.fromtimestamp(float(value), UTC)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def from_iso(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


_semaphores: "weakref.WeakKeyDictionary[httpx.AsyncClient, dict[str, asyncio.Semaphore]]" = weakref.WeakKeyDictionary()


async def get(
    client: httpx.AsyncClient, url: str, *, ua: str = USER_AGENT
) -> httpx.Response:
    """GET with per-host concurrency cap and timeout; raises on non-2xx."""
    host = urlparse(url).netloc
    sems = _semaphores.setdefault(client, {})
    if host not in sems:
        sems[host] = asyncio.Semaphore(PER_HOST_LIMIT)
    sem = sems[host]
    async with sem:
        resp = await client.get(url, headers={"User-Agent": ua}, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp


async def harvest(sources: list[Source], client: httpx.AsyncClient) -> HarvestReport:
    async def run(src: Source) -> tuple[str, list[Job], str | None]:
        try:
            return src.name, await src.fetch(client), None
        except Exception as e:  # noqa: BLE001 - one source failing must never stop the others
            return src.name, [], f"{type(e).__name__}: {e}"

    report = HarvestReport()
    for name, jobs, err in await asyncio.gather(*(run(s) for s in sources)):
        report.jobs.extend(jobs)
        report.per_source[name] = SourceResult(
            count=len(jobs), error=err, skipped=getattr(jobs, "skipped", 0)
        )
    return report

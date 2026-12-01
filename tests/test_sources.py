import json
from pathlib import Path

import httpx
import pytest
import respx

from jobhunt.models import Job
from jobhunt.sources import all_sources, harvest
from jobhunt.sources.base import strip_html

FIX = Path(__file__).parent / "fixtures" / "sources"


def _fx(name: str) -> str:
    return (FIX / name).read_text()


def _mock_all(router: respx.MockRouter) -> None:
    router.get(host="boards-api.greenhouse.io").respond(200, text=_fx("greenhouse.json"))
    router.get(host="api.lever.co").respond(200, text=_fx("lever.json"))
    router.get(host="api.ashbyhq.com").respond(200, text=_fx("ashby.json"))
    router.get(host="remotive.com").respond(200, text=_fx("remotive.json"))
    router.get(host="remoteok.com").respond(200, text=_fx("remoteok.json"))
    router.get(host="himalayas.app").respond(200, text=_fx("himalayas.json"))
    router.get(host="jobicy.com").respond(200, text=_fx("jobicy.json"))
    router.get(host="weworkremotely.com").respond(200, text=_fx("wwr.xml"))
    router.get(host="hn.algolia.com", path="/api/v1/search_by_date").respond(
        200, text=_fx("hn_search.json")
    )
    router.get(host="hn.algolia.com", path__startswith="/api/v1/items/").respond(
        200, text=_fx("hn_items.json")
    )


BOARDS = {"greenhouse": ["gitlab"], "lever": ["palantir"], "ashby": ["ashby"]}


async def test_each_adapter_parses_fixture():
    with respx.mock(assert_all_called=False) as router:
        _mock_all(router)
        async with httpx.AsyncClient() as client:
            report = await harvest(all_sources(BOARDS), client)
    expected = {
        "greenhouse:gitlab",
        "lever:palantir",
        "ashby:ashby",
        "remotive",
        "remoteok",
        "himalayas",
        "jobicy",
        "wwr",
        "hn",
    }
    assert set(report.per_source) == expected
    for name in expected:
        assert report.per_source[name].error is None, name
        assert report.per_source[name].count >= 1, name
    by_source: dict[str, list[Job]] = {}
    for j in report.jobs:
        by_source.setdefault(j.source, []).append(j)
        assert j.title and j.url and j.description and j.company, j
        assert "<" not in j.description
        assert len(j.id) == 40
    assert set(by_source) == {n.split(":")[0] for n in expected}


async def test_source_error_is_reported_not_raised():
    with respx.mock(assert_all_called=False) as router:
        router.get(host="remotive.com").respond(500)
        router.get(host="remoteok.com").respond(200, text=_fx("remoteok.json"))
        router.get(host="himalayas.app").respond(200, text=_fx("himalayas.json"))
        router.get(host="jobicy.com").respond(200, text=_fx("jobicy.json"))
        router.get(host="weworkremotely.com").respond(200, text=_fx("wwr.xml"))
        router.get(host="hn.algolia.com").respond(404)
        async with httpx.AsyncClient() as client:
            report = await harvest(all_sources({}), client)
    assert report.per_source["remotive"].error
    assert report.per_source["remotive"].count == 0
    assert report.per_source["hn"].error
    assert report.per_source["remoteok"].error is None
    assert report.per_source["remoteok"].count >= 1
    assert any(j.source == "jobicy" for j in report.jobs)


def test_strip_html():
    assert strip_html("<p>Hi&nbsp;<b>there</b></p><ul><li>a</li></ul>") == "Hi there\na"
    assert strip_html("&lt;p&gt;escaped &amp;amp; text&lt;/p&gt;") == "escaped & text"


async def test_hn_parses_top_level_comments():
    with respx.mock(assert_all_called=False) as router:
        _mock_all(router)
        async with httpx.AsyncClient() as client:
            report = await harvest([s for s in all_sources({}) if s.name == "hn"], client)
    job = report.jobs[0]
    assert job.url.startswith("https://news.ycombinator.com/item?id=")
    assert "|" not in job.company
    assert job.company


@pytest.mark.parametrize("name", ["greenhouse", "lever", "ashby"])
def test_board_sources_named_per_slug(name):
    names = [s.name for s in all_sources({name: ["a", "b"]})]
    assert f"{name}:a" in names and f"{name}:b" in names


def test_malformed_item_is_skipped_not_fatal():
    from jobhunt.sources.greenhouse import parse

    data = json.loads(_fx("greenhouse.json"))
    n = len(data["jobs"])
    del data["jobs"][0]["title"]
    jobs = parse(data, "gitlab")
    assert len(jobs) == n - 1
    assert jobs.skipped == 1


def test_wwr_skips_linkless_and_falls_back_company():
    from jobhunt.sources.wwr import parse

    xml = (
        "<rss><channel><title>WWR</title>"
        "<item><title>NoLink</title></item>"
        "<item><title>Plain Title</title><link>https://x/1</link>"
        "<description>d</description></item></channel></rss>"
    )
    jobs = parse(xml)
    assert len(jobs) == 1
    assert jobs[0].company == "WWR"


def test_wwr_empty_company_prefix_falls_back():
    from jobhunt.sources.wwr import parse

    xml = (
        "<rss><channel><title>WWR</title>"
        "<item><title>: Staff Engineer</title><link>https://x/2</link>"
        "<description>d</description></item></channel></rss>"
    )
    job = parse(xml)[0]
    assert job.company == "WWR"
    assert job.title == "Staff Engineer"


def test_ashby_hybrid_is_not_remote():
    from jobhunt.sources import ashby

    def posting(wt, is_remote):
        return {
            "title": "Engineer", "jobUrl": f"https://x/{wt}", "location": "San Francisco",
            "isRemote": is_remote, "workplaceType": wt, "descriptionPlain": "d",
        }

    jobs = ashby.parse({"jobs": [posting("Hybrid", True), posting("Remote", True), posting(None, True)]}, "co")
    assert [j.remote for j in jobs] == [False, True, True]

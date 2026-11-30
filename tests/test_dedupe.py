import json
from pathlib import Path

from jobhunt.dedupe import key
from jobhunt.models import Job
from jobhunt.sources.greenhouse import parse as parse_gh
from jobhunt.sources.remotive import parse as parse_remotive

FIX = Path(__file__).parent / "fixtures" / "sources"


def _job(company="Acme", title="Backend Engineer", location="Remote", remote=None):
    return Job(
        id="x",
        source="t",
        company=company,
        title=title,
        url="https://x/1",
        location=location,
        remote=remote,
        description="d",
    )


def test_dedupe_cross_source():
    gh = parse_gh(json.loads((FIX / "greenhouse.json").read_text()), "gitlab")[0]
    rm = parse_remotive(json.loads((FIX / "remotive.json").read_text()))[0]
    assert gh.source != rm.source
    assert key(gh) == key(rm)


def test_dedupe_distinguishes_locations():
    assert key(_job(location="Gurugram")) != key(_job(location="Remote"))
    assert key(_job(location="Gurugram, India")) != key(_job(location="Bengaluru"))


def test_dedupe_normalizes_company_and_title():
    a = _job(company="Acme Technologies Pvt. Ltd.", title="Sr. Backend Engineer")
    b = _job(company="acme", title="Senior Backend Engineer")
    assert key(a) == key(b)


def test_unknown_location_bucket():
    assert key(_job(location="")) == key(_job(location="  "))
    assert key(_job(location="")) != key(_job(location="Remote"))


def test_store_uses_dedupe_key_by_default(tmp_path):
    from jobhunt.db import Store

    s = Store(tmp_path / "t.db")
    a = _job(company="Acme Inc")
    a.id = "a"
    b = _job(company="acme", title="backend engineer!")
    b.id = "b"
    assert len(s.upsert_jobs([a])) == 1
    assert s.upsert_jobs([b]) == []


def test_dedupe_slug_vs_display_name():
    slug = key(_job(company="scaleai"))
    assert slug == key(_job(company="Scale AI"))
    assert slug == key(_job(company="Scale-AI"))
    assert key(_job(company="grafanalabs")) == key(_job(company="Grafana Labs"))


def test_suffix_only_company_does_not_collapse():
    assert key(_job(company="Ltd")) != key(_job(company="Inc."))
    assert key(_job(company="Ltd")).startswith("ltd|")

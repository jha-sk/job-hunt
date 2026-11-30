from datetime import UTC, datetime

from jobhunt.db import Store
from jobhunt.models import Job


def make_job(job_id: str) -> Job:
    return Job(
        id=job_id,
        source="test",
        company="Acme",
        title="Engineer",
        url=f"https://example.com/{job_id}",
        location="Remote",
        description="desc",
        posted_at=datetime(2026, 11, 29, tzinfo=UTC),
    )


def test_upsert_returns_only_new(tmp_path):
    store = Store(tmp_path / "jobs.db")
    jobs = [make_job("a"), make_job("b")]

    assert len(store.upsert_jobs(jobs)) == 2
    assert store.upsert_jobs(jobs) == []


def test_deferred_roundtrip(tmp_path):
    store = Store(tmp_path / "jobs.db")

    store.defer("a", tier="stretch", reason="rate limited")

    assert store.pop_deferred(10) == ["a"]
    assert store.pop_deferred(10) == []

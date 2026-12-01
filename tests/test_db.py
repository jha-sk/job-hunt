import sqlite3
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
    store = Store(tmp_path / "jobs.db", dedupe_key=lambda j: j.id)
    jobs = [make_job("a"), make_job("b")]

    assert len(store.upsert_jobs(jobs)) == 2
    assert store.upsert_jobs(jobs) == []


def test_deferred_roundtrip(tmp_path):
    store = Store(tmp_path / "jobs.db")

    store.defer("a", tier="stretch", reason="rate limited")

    assert store.peek_deferred(10) == ["a"]
    assert store.peek_deferred(10) == ["a"]  # read-only
    store.remove_deferred(["a"])
    assert store.peek_deferred(10) == []


def test_upsert_same_id_new_key_is_not_error(tmp_path):
    store = Store(tmp_path / "jobs.db", dedupe_key=lambda j: j.title)
    assert len(store.upsert_jobs([make_job("a")])) == 1

    changed = make_job("a").model_copy(update={"title": "Other"})
    result = store.upsert_jobs(
        [changed, make_job("b").model_copy(update={"title": "Third"})]
    )

    assert [j.id for j in result] == ["b"]


def test_custom_dedupe_key_collapses_different_ids(tmp_path):
    store = Store(tmp_path / "jobs.db", dedupe_key=lambda j: j.company)

    assert [j.id for j in store.upsert_jobs([make_job("a")])] == ["a"]
    assert store.upsert_jobs([make_job("b")]) == []


def test_peek_deferred_respects_limit_and_order(tmp_path):
    store = Store(tmp_path / "jobs.db")
    for job_id in ["a", "b", "c"]:
        store.defer(job_id, tier="stretch", reason="r")

    assert store.peek_deferred(2) == ["a", "b"]
    store.remove_deferred(["a", "b"])
    assert store.peek_deferred(10) == ["c"]
    store.remove_deferred([])  # no-op


def test_save_score_stores_row(tmp_path):
    path = tmp_path / "jobs.db"
    store = Store(path)

    store.save_score("a", "ELIGIBLE", ["fits"], 0.5, {"k": 1})

    row = (
        sqlite3.connect(path)
        .execute(
            "SELECT eligibility, reasons_json, fit, extraction_json FROM scores WHERE job_id = 'a'"
        )
        .fetchone()
    )
    assert row == ("ELIGIBLE", '["fits"]', 0.5, '{"k": 1}')


def test_record_run_stores_utc_iso(tmp_path):
    path = tmp_path / "jobs.db"
    store = Store(path)
    naive = datetime(2026, 11, 30, 9, 0)

    run_id = store.record_run(naive, naive, "ok", {"new": 2})

    row = (
        sqlite3.connect(path)
        .execute(
            "SELECT started_at, finished_at, status, summary_json FROM runs WHERE id = ?",
            (run_id,),
        )
        .fetchone()
    )
    assert row == (
        "2026-11-30T09:00:00+00:00",
        "2026-11-30T09:00:00+00:00",
        "ok",
        '{"new": 2}',
    )


def test_kv_roundtrip(tmp_path):
    store = Store(tmp_path / "jobs.db")
    assert store.get_kv("fx:2026-11-30") is None
    store.put_kv("fx:2026-11-30", '{"USD": 1.0}')
    store.put_kv("fx:2026-11-30", '{"USD": 1.0, "INR": 88}')
    assert store.get_kv("fx:2026-11-30") == '{"USD": 1.0, "INR": 88}'


def test_get_job_roundtrip(tmp_path):
    store = Store(tmp_path / "jobs.db")
    job = make_job("a")
    store.upsert_jobs([job])
    assert store.get_job("a") == job
    assert store.get_job("missing") is None

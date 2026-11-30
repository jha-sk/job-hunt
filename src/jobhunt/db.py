import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from jobhunt.dedupe import key as default_dedupe_key
from jobhunt.models import Job

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    dedupe_key TEXT NOT NULL,
    json TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_dedupe_key ON jobs(dedupe_key);
CREATE TABLE IF NOT EXISTS scores (
    job_id TEXT PRIMARY KEY,
    eligibility TEXT NOT NULL,
    reasons_json TEXT NOT NULL,
    fit REAL,
    extraction_json TEXT NOT NULL,
    scored_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS deferred (
    job_id TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    status TEXT NOT NULL,
    summary_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _iso_utc(dt: datetime) -> str:
    """ISO-8601 UTC; naive datetimes are treated as UTC."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _now() -> str:
    return _iso_utc(datetime.now(UTC))


class Store:
    def __init__(
        self,
        path: Path,
        dedupe_key: Callable[[Job], str] = default_dedupe_key,
    ):
        self._conn = sqlite3.connect(path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._dedupe_key = dedupe_key

    def upsert_jobs(self, jobs: list[Job]) -> list[Job]:
        """Store jobs; return only those whose dedupe key was not seen before."""
        new: list[Job] = []
        now = _now()
        with self._conn:
            for job in jobs:
                key = self._dedupe_key(job)
                seen = self._conn.execute(
                    "SELECT 1 FROM jobs WHERE id = ? OR dedupe_key = ?", (job.id, key)
                ).fetchone()
                if seen:
                    self._conn.execute(
                        "UPDATE jobs SET last_seen = ? WHERE id = ? OR dedupe_key = ?",
                        (now, job.id, key),
                    )
                    continue
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO jobs"
                    " (id, dedupe_key, json, first_seen, last_seen)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (job.id, key, job.model_dump_json(), now, now),
                )
                if cur.rowcount:
                    new.append(job)
        return new

    def get_job(self, job_id: str) -> Job | None:
        row = self._conn.execute("SELECT json FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return Job.model_validate_json(row[0]) if row else None

    def get_kv(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def get_latest_kv(self, prefix: str) -> str | None:
        """Value of the lexicographically greatest key starting with `prefix`."""
        row = self._conn.execute(
            "SELECT value FROM kv WHERE key LIKE ? ORDER BY key DESC LIMIT 1", (prefix + "%",)
        ).fetchone()
        return row[0] if row else None

    def put_kv(self, key: str, value: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO kv (key, value, updated_at) VALUES (?, ?, ?)",
                (key, value, _now()),
            )

    def save_score(
        self,
        job_id: str,
        eligibility: str,
        reasons: list[str],
        fit: float | None,
        extraction: dict,
    ) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO scores"
                " (job_id, eligibility, reasons_json, fit, extraction_json, scored_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    str(eligibility),
                    json.dumps(reasons),
                    fit,
                    json.dumps(extraction),
                    _now(),
                ),
            )

    def defer(self, job_id: str, tier: str, reason: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO deferred (job_id, tier, reason, created_at)"
                " VALUES (?, ?, ?, ?)",
                (job_id, tier, reason, _now()),
            )

    def pop_deferred(self, limit: int) -> list[str]:
        """Remove and return up to `limit` deferred job ids, oldest first."""
        with self._conn:
            rows = self._conn.execute(
                "DELETE FROM deferred WHERE job_id IN ("
                " SELECT job_id FROM deferred ORDER BY created_at, job_id LIMIT ?)"
                " RETURNING job_id, created_at",
                (limit,),
            ).fetchall()
        # RETURNING order is unspecified, so sort to keep oldest-first.
        return [job_id for job_id, _ in sorted(rows, key=lambda r: (r[1], r[0]))]

    def record_run(
        self,
        started_at: datetime,
        finished_at: datetime,
        status: str,
        summary: dict,
    ) -> int:
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO runs (started_at, finished_at, status, summary_json)"
                " VALUES (?, ?, ?, ?)",
                (
                    _iso_utc(started_at),
                    _iso_utc(finished_at),
                    status,
                    json.dumps(summary),
                ),
            )
        return cur.lastrowid

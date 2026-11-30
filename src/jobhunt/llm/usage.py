import sqlite3
from datetime import UTC, datetime
from pathlib import Path


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


class UsageStore:
    """Per-model daily call/exhaustion counters (day = UTC date)."""

    def __init__(self, path: Path | str = ":memory:"):
        self._db = sqlite3.connect(str(path))
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS model_usage("
            "model TEXT, day TEXT, calls INT DEFAULT 0, exhausted INT DEFAULT 0, "
            "PRIMARY KEY(model, day))"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS provider_usage("
            "provider TEXT, day TEXT, calls INT DEFAULT 0, PRIMARY KEY(provider, day))"
        )
        self._db.commit()

    def _row(self, model: str) -> tuple[int, int]:
        r = self._db.execute(
            "SELECT calls, exhausted FROM model_usage WHERE model=? AND day=?", (model, _today())
        ).fetchone()
        return r or (0, 0)

    def record_call(self, model: str, provider: str | None = None) -> None:
        if provider:
            self._db.execute(
                "INSERT INTO provider_usage(provider, day, calls) VALUES(?,?,1) "
                "ON CONFLICT(provider, day) DO UPDATE SET calls = calls + 1",
                (provider, _today()),
            )
        self._db.execute(
            "INSERT INTO model_usage(model, day, calls, exhausted) VALUES(?,?,1,0) "
            "ON CONFLICT(model, day) DO UPDATE SET calls = calls + 1",
            (model, _today()),
        )
        self._db.commit()

    def mark_exhausted(self, model: str) -> None:
        self._db.execute(
            "INSERT INTO model_usage(model, day, calls, exhausted) VALUES(?,?,0,1) "
            "ON CONFLICT(model, day) DO UPDATE SET exhausted = 1",
            (model, _today()),
        )
        self._db.commit()

    def calls_today(self, model: str) -> int:
        return self._row(model)[0]

    def is_exhausted(self, model: str, rpd: int) -> bool:
        calls, exhausted = self._row(model)
        return bool(exhausted) or calls >= rpd

    def provider_calls_today(self, provider: str) -> int:
        r = self._db.execute(
            "SELECT calls FROM provider_usage WHERE provider=? AND day=?", (provider, _today())
        ).fetchone()
        return r[0] if r else 0

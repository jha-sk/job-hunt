import asyncio
import json
import os
import re
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import litellm
import yaml
from pydantic import BaseModel, ValidationError

from jobhunt.llm.redact import redact
from jobhunt.llm.usage import UsageStore

_DAILY = re.compile(r"per[ -]?day|daily|RPD|quota exceeded for .*day", re.IGNORECASE)
_MAX_MINUTE_WAITS = 2


class TierExhausted(Exception):
    def __init__(self, tier: str, retry_after: datetime | None = None):
        super().__init__(f"tier {tier} exhausted (retry after {retry_after})")
        self.tier = tier
        self.retry_after = retry_after


class AllModelsFailed(Exception):
    """Every model in the tier failed without any quota exhaustion (bad JSON, 5xx, auth, no keys)."""

    def __init__(self, tier: str):
        super().__init__(f"all models in tier {tier} failed")
        self.tier = tier


class DeadlineReached(Exception):
    def __init__(self, tier: str):
        super().__init__(f"deadline reached in tier {tier}")
        self.tier = tier


# Free-tier secret names in the workflow -> the env names litellm reads.
_ENV_ALIASES = {"CF_ACCOUNT_ID": "CLOUDFLARE_ACCOUNT_ID", "CF_API_TOKEN": "CLOUDFLARE_API_KEY"}


def _retry_after(exc: Exception) -> float:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return min(float(headers.get("retry-after", 30)), 60.0)
    except (TypeError, ValueError):
        return 30.0


class Router:
    def __init__(
        self,
        models_cfg: Path,
        admitted: set[str] | None = None,
        usage: UsageStore | None = None,
        secrets: list[str] | None = None,
        log_path: Path = Path("logs/llm.jsonl"),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.cfg = yaml.safe_load(Path(models_cfg).read_text())
        self.admitted = admitted
        self.usage = usage or UsageStore()
        self.secrets = secrets or []
        self.log_path = Path(log_path)
        self._sleep = sleep
        self._last: dict[str, float] = {}
        for src, dst in _ENV_ALIASES.items():
            if os.environ.get(src) and not os.environ.get(dst):
                os.environ[dst] = os.environ[src]

    async def _wait(self, seconds: float, tier: str, deadline: float | None) -> None:
        if deadline is not None and time.monotonic() + seconds > deadline:
            raise DeadlineReached(tier)
        await self._sleep(seconds)

    async def _throttle(self, m: dict, tier: str, deadline: float | None) -> None:
        interval = 60.0 / m["rpm"]
        wait = self._last.get(m["id"], 0.0) + interval - time.monotonic()
        if wait > 0:
            await self._wait(wait, tier, deadline)
        self._last[m["id"]] = time.monotonic()

    def _log(self, model: str, tier: str, ok: bool, started: float, tokens: int) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "model": model,
            "tier": tier,
            "ok": ok,
            "latency_ms": int((time.monotonic() - started) * 1000),
            "tokens": tokens,
        }
        with self.log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    async def structured(
        self,
        tier: Literal["A", "B"],
        prompt: str,
        schema: type[BaseModel],
        deadline: float | None = None,
    ) -> BaseModel:
        full = (
            f"{prompt}\n\nRespond with a single JSON object matching this JSON Schema:\n"
            f"{json.dumps(schema.model_json_schema())}"
        )
        messages = [{"role": "user", "content": redact(full, self.secrets)}]
        any_exhausted = False
        for m in self.cfg[tier]:  # only this tier's chain: never consult the other
            if deadline is not None and time.monotonic() >= deadline:
                raise DeadlineReached(tier)
            mid = m["id"]
            if self.admitted is not None and mid not in self.admitted:
                continue
            key = os.environ.get(m.get("key_env", ""))
            if not key:
                continue  # unconfigured, not exhausted
            if self.usage.is_exhausted(mid, m["rpd"]):
                any_exhausted = True
                continue
            result = await self._try_model(m, tier, messages, key, schema, deadline)
            if result is not None:
                return result
            any_exhausted = any_exhausted or self.usage.is_exhausted(mid, m["rpd"])
        if not any_exhausted:
            raise AllModelsFailed(tier)
        now = datetime.now(UTC)
        retry = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        raise TierExhausted(tier, retry)

    async def _try_model(self, m, tier, messages, key, schema, deadline=None) -> BaseModel | None:
        mid = m["id"]
        kwargs = {"api_key": key, "response_format": {"type": "json_object"}}
        if m.get("api_base"):
            kwargs["api_base"] = m["api_base"]
        parse_attempts = 0
        minute_waits = 0
        while parse_attempts < 2:
            await self._throttle(m, tier, deadline)
            started = time.monotonic()
            try:
                self.usage.record_call(mid)
                resp = await litellm.acompletion(model=mid, messages=messages, **kwargs)
            except litellm.RateLimitError as e:
                self._log(mid, tier, False, started, 0)
                if _DAILY.search(str(e)):
                    self.usage.mark_exhausted(mid)
                    return None
                minute_waits += 1
                if minute_waits > _MAX_MINUTE_WAITS:
                    return None
                await self._wait(_retry_after(e), tier, deadline)
                continue
            except Exception as e:  # noqa: BLE001 - any provider error means try the next model
                self._log(mid, tier, False, started, 0)
                if getattr(e, "status_code", None) == 429 and _DAILY.search(str(e)):
                    self.usage.mark_exhausted(mid)
                return None
            content = resp.choices[0].message.content or ""
            tokens = getattr(getattr(resp, "usage", None), "total_tokens", 0) or 0
            try:
                start, end = content.index("{"), content.rindex("}")
                out = schema.model_validate_json(content[start : end + 1])
            except (ValueError, ValidationError):
                self._log(mid, tier, False, started, tokens)
                parse_attempts += 1
                continue
            self._log(mid, tier, True, started, tokens)
            return out
        return None

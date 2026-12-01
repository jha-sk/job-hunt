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

from jobhunt.llm import opencode_cli
from jobhunt.llm.redact import redact
from jobhunt.llm.usage import UsageStore

_DAILY = re.compile(r"per[ -]?day|daily|RPD|quota exceeded for .*day", re.IGNORECASE)
_UPSTREAM = re.compile(r"temporarily rate-limited|rate-limited upstream", re.IGNORECASE)
_KEYLIKE = re.compile(r"\b(?:sk|gsk|nvapi|AIza)[-_A-Za-z0-9]{8,}|Bearer\s+\S+")
_MAX_MINUTE_WAITS = 2
_MAX_UPSTREAM_429S = 2
_MAX_TOTAL_WAIT_S = 90.0
_ERR_CHARS = 120


# OpenCode Zen's free limit is a small rolling allowance: a few calls, then a refusal carrying
# retryAfterMs (2026-12-01: ~23 h). Honour the server's wait; fall back to an hour without one.
OPENCODE_COOLDOWN_S = 3600.0

class TierExhausted(Exception):
    def __init__(self, tier: str, retry_after: datetime | None = None, reason: str | None = None):
        super().__init__(f"tier {tier} exhausted (retry after {retry_after})")
        self.tier = tier
        self.retry_after = retry_after
        self.reason = reason


class AllModelsFailed(Exception):
    """Every model in the tier failed without any quota exhaustion (bad JSON, 5xx, auth, no keys)."""

    def __init__(self, tier: str, reason: str | None = None):
        super().__init__(f"all models in tier {tier} failed")
        self.tier = tier
        self.reason = reason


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


class _WaitCapReached(Exception):
    pass


def model_usable(m: dict) -> bool:
    """A model can be called when its key is set (litellm) or its CLI binary exists."""
    if m.get("transport") == "opencode-cli":
        return opencode_cli.available()
    return bool(os.environ.get(m.get("key_env", "")))


def _provider(m: dict) -> str:
    return m.get("provider") or m["id"].split("/", 1)[0]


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
        self._upstream_limited: set[str] = set()
        self._waited = 0.0  # seconds slept in the current structured() call
        for src, dst in _ENV_ALIASES.items():
            if os.environ.get(src) and not os.environ.get(dst):
                os.environ[dst] = os.environ[src]

    async def _wait(self, seconds: float, tier: str, deadline: float | None) -> None:
        if deadline is not None and time.monotonic() + seconds > deadline:
            raise DeadlineReached(tier)
        if self._waited + seconds > _MAX_TOTAL_WAIT_S:
            raise _WaitCapReached
        self._waited += seconds
        await self._sleep(seconds)

    async def _throttle(self, m: dict, tier: str, deadline: float | None) -> None:
        interval = 60.0 / m["rpm"]
        wait = self._last.get(m["id"], 0.0) + interval - time.monotonic()
        if wait > 0:
            await self._wait(wait, tier, deadline)
        self._last[m["id"]] = time.monotonic()

    def _err_text(self, e: Exception, key: str) -> str:
        msg = redact(str(e), [*self.secrets, key])  # redact first: truncation could split a secret
        msg = _KEYLIKE.sub("[REDACTED]", " ".join(msg.split()))
        return f"{type(e).__name__}: {msg}"[: len(type(e).__name__) + 2 + _ERR_CHARS]

    def _log(
        self, model: str, tier: str, ok: bool, started: float, tokens: int, error: str | None = None
    ) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "model": model,
            "tier": tier,
            "ok": ok,
            "latency_ms": int((time.monotonic() - started) * 1000),
            "tokens": tokens,
        }
        if error:
            rec["error"] = error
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
        self._upstream_limited = set()
        messages = [{"role": "user", "content": redact(full, self.secrets)}]
        any_exhausted = False
        reasons: set[str] = set()
        self._waited = 0.0
        providers = self.cfg.get("providers") or {}
        for m in self.cfg[tier]:  # only this tier's chain: never consult the other
            if deadline is not None and time.monotonic() >= deadline:
                raise DeadlineReached(tier)
            mid = m["id"]
            if self.admitted is not None and mid not in self.admitted:
                continue
            if not model_usable(m):
                continue  # unconfigured, not exhausted
            key = os.environ.get(m.get("key_env", ""), "")
            if self.usage.is_exhausted(mid, m["rpd"]):
                any_exhausted = True
                continue
            prov = _provider(m)
            budget = (providers.get(prov) or {}).get("rpd")
            if budget is not None and self.usage.provider_calls_today(prov) >= budget:
                any_exhausted = True
                reasons.add("provider budget")
                continue
            try:
                result = await self._try_model(m, tier, messages, key, schema, deadline)
            except _WaitCapReached:
                reasons.add("upstream rate-limited")
                continue
            if result is not None:
                return result
            if mid in self._upstream_limited:
                reasons.add("upstream rate-limited")
            any_exhausted = any_exhausted or self.usage.is_exhausted(mid, m["rpd"])
        reason = ", ".join(sorted(reasons)) or None
        if not any_exhausted:
            raise AllModelsFailed(tier, reason)
        now = datetime.now(UTC)
        retry = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        raise TierExhausted(tier, retry, reason)

    async def _try_model(self, m, tier, messages, key, schema, deadline=None) -> BaseModel | None:
        mid = m["id"]
        kwargs = {"api_key": key, "response_format": {"type": "json_object"}}
        if m.get("api_base"):
            kwargs["api_base"] = m["api_base"]
        if m.get("extra_body"):  # provider-specific knobs, e.g. OpenRouter reasoning effort
            kwargs["extra_body"] = m["extra_body"]
        cli = m.get("transport") == "opencode-cli"
        parse_attempts = 0
        minute_waits = 0
        upstream_429s = 0
        while parse_attempts < 2:
            await self._throttle(m, tier, deadline)
            started = time.monotonic()
            try:
                self.usage.record_call(mid, _provider(m))
                if cli:
                    content = await opencode_cli.complete(mid, messages[0]["content"])
                    tokens = 0
                else:
                    resp = await litellm.acompletion(model=mid, messages=messages, **kwargs)
            except opencode_cli.OpenCodeUsageLimit as e:
                self._log(mid, tier, False, started, 0, self._err_text(e, key))
                self.usage.mark_cooldown(mid, e.retry_after_s or OPENCODE_COOLDOWN_S)
                return None
            except litellm.RateLimitError as e:
                self._log(mid, tier, False, started, 0, self._err_text(e, key))
                if _DAILY.search(str(e)):
                    self.usage.mark_exhausted(mid)
                    return None
                if _UPSTREAM.search(str(e)):
                    upstream_429s += 1
                    if upstream_429s >= _MAX_UPSTREAM_429S:
                        self._upstream_limited.add(mid)
                        return None  # not a daily limit: move on, do not mark exhausted
                minute_waits += 1
                if minute_waits > _MAX_MINUTE_WAITS:
                    return None
                await self._wait(_retry_after(e), tier, deadline)
                continue
            except Exception as e:  # noqa: BLE001 - any provider error means try the next model
                self._log(mid, tier, False, started, 0, self._err_text(e, key))
                if getattr(e, "status_code", None) == 429 and _DAILY.search(str(e)):
                    self.usage.mark_exhausted(mid)
                return None
            if not cli:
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

"""Transport for OpenCode Zen free models, which only work through the `opencode` CLI.

Safety: the subprocess runs in a fresh temp directory (never the repo) holding an opencode.json
that denies every tool, and `--auto` is never passed, so the model can only emit text.
"""

import asyncio
import json
import re
import shutil
import tempfile
from pathlib import Path

DEFAULT_TIMEOUT_S = 120.0
_MAX_ARG_CHARS = 30_000  # longer prompts go through --file
_LIMIT = re.compile(r"FreeUsageLimit|free-limit|rate limit|usage limit", re.IGNORECASE)

_TOOLS = ["read", "edit", "write", "patch", "glob", "grep", "list", "bash", "shell", "task", "skill", "lsp", "todowrite", "todoread", "question", "webfetch", "websearch", "browser", "external_directory", "subagent", "doom_loop"]
DENY_ALL_CONFIG = {
    "$schema": "https://opencode.ai/config.json",
    "permission": {"*": "deny", **{t: "deny" for t in _TOOLS}},
    "tools": {t: False for t in _TOOLS},
    "autoupdate": False,
}


class OpenCodeError(Exception):
    pass


class OpenCodeUsageLimit(OpenCodeError):
    """Free quota spent; `retry_after_s` is the server's own wait time when it sent one."""

    def __init__(self, msg: str, retry_after_s: float | None = None):
        super().__init__(msg)
        self.retry_after_s = retry_after_s


_RETRY_AFTER = re.compile(r'"retryAfterMs"\s*:\s*(\d+)')


def available() -> bool:
    return shutil.which("opencode") is not None


def _parse(stdout: str) -> tuple[str, str | None]:
    """Return (assistant text, error text) from `--format json` (one JSON event per line).

    Text lives in events {"type": "text", "part": {"text": ...}}; failures are
    {"type": "error", "error": {...}}. Non-JSON output is returned as-is (default-format fallback).
    """
    texts: list[str] = []
    errors: list[str] = []
    plain: list[str] = []
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            plain.append(line)
            continue
        if not isinstance(ev, dict):
            plain.append(line)
        elif ev.get("type") == "error":
            errors.append(json.dumps(ev.get("error", ev)))
        elif ev.get("type") == "text":
            part = ev.get("part") or {}
            if isinstance(part.get("text"), str):
                texts.append(part["text"])
    if texts:
        return "".join(texts), "\n".join(errors) or None
    return "\n".join(plain), "\n".join(errors) or None


async def complete(model_id: str, prompt: str, timeout_s: float | None = None) -> str:
    timeout_s = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s
    exe = shutil.which("opencode")
    if exe is None:
        raise OpenCodeError("opencode binary not found")
    with tempfile.TemporaryDirectory(prefix="jobhunt-opencode-") as td:
        cwd = Path(td)
        (cwd / "opencode.json").write_text(json.dumps(DENY_ALL_CONFIG))
        args = ["run", "-m", model_id, "--archived", "--format", "json"]
        if len(prompt) > _MAX_ARG_CHARS:
            (cwd / "prompt.txt").write_text(prompt)
            args += ["--file", str(cwd / "prompt.txt"), "--", "Follow the instructions in the attached file."]
        else:
            args += ["--", prompt]
        proc = await asyncio.create_subprocess_exec(
            exe,
            *args,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout_s)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            raise OpenCodeError(f"opencode timed out after {timeout_s}s") from None
        except BaseException:
            proc.kill()
            await proc.wait()
            raise
    stdout = out.decode(errors="replace")
    text, error = _parse(stdout)
    blob = f"{error or ''}\n{err.decode(errors='replace')}"
    if (error or proc.returncode) and _LIMIT.search(blob + stdout):
        m = _RETRY_AFTER.search(blob + stdout)
        raise OpenCodeUsageLimit(
            "opencode free usage limit reached", int(m.group(1)) / 1000 if m else None
        )
    if proc.returncode or error:
        raise OpenCodeError(f"opencode failed (exit {proc.returncode}): {(error or blob).strip()[:200]}")
    return text

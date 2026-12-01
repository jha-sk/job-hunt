"""Scan a tree for personal data before it is published.

Usage: python scripts/leak_scan.py <dir> --deny-file <path>

Exits 1 if any finding is printed as `path:line: kind`, 0 otherwise.
Kinds: denied, email, phone, db-file (db-file is reported at line 0).
"""

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = {".git", ".venv", ".superpowers", "__pycache__"}
DB_SUFFIXES = (".db", ".sqlite")
ALLOWED_EMAIL_DOMAINS = {"example.com", "users.noreply.github.com"}

PHONE_EXEMPT_GLOBS = ("tests/fixtures/**", "evals/gold/**")
PRAGMA = "leak-scan: allow"  # suppresses phone/email findings on that line, never `denied`

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Indian mobile (optionally +91 prefixed, optional space/hyphen grouping) or E.164.
PHONE_RES = [
    re.compile(r"(?<![\w+])(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\w)"),
    re.compile(r"(?<!\w)\+\d{9,15}(?!\d)"),
]


def git_ignored(root: Path, rel_paths: list[str]) -> set[str]:
    """Return the subset of rel_paths that git ignores (empty outside a repo)."""
    inside = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
        check=False,
        capture_output=True,
        text=True,
    )
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return set()
    if not rel_paths:
        return set()
    result = subprocess.run(
        ["git", "-C", str(root), "check-ignore", "--stdin", "-z"],
        check=False,
        input="\0".join(rel_paths) + "\0",
        capture_output=True,
        text=True,
    )
    # Exit 1 means nothing matched; anything but 0/1 is an error.
    if result.returncode not in (0, 1):
        raise SystemExit(f"git check-ignore failed: {result.stderr.strip()}")
    return {p for p in result.stdout.split("\0") if p}


def collect_files(root: Path) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            found.append(str(Path(dirpath, name).relative_to(root)))
    found.sort()
    ignored = git_ignored(root, found)
    return [p for p in found if p not in ignored]


def load_deny(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip().lower() for line in lines if line.strip()]


def email_allowed(match: str) -> bool:
    domain = match.rsplit("@", 1)[1].lower()
    return match.lower().startswith("noreply@") or domain in ALLOWED_EMAIL_DOMAINS


def phone_exempt(rel: str) -> bool:
    return any(fnmatch.fnmatch(rel, g) for g in PHONE_EXEMPT_GLOBS)


def scan_line(line: str, deny: list[str], check_phone: bool = True) -> set[str]:
    kinds: set[str] = set()
    lowered = line.lower()
    if any(term in lowered for term in deny):
        kinds.add("denied")
    if PRAGMA in line:
        return kinds
    for match in EMAIL_RE.finditer(line):
        if not email_allowed(match.group(0)):
            kinds.add("email")
    if check_phone and any(rx.search(line) for rx in PHONE_RES):
        kinds.add("phone")
    return kinds


def scan(root: Path, deny: list[str]) -> list[str]:
    findings: list[str] = []
    for rel in collect_files(root):
        if rel.lower().endswith(DB_SUFFIXES):
            findings.append(f"{rel}:0: db-file")
        text = (root / rel).read_bytes().decode("utf-8", errors="replace")
        check_phone = not phone_exempt(rel)
        for number, line in enumerate(text.splitlines(), start=1):
            for kind in sorted(scan_line(line, deny, check_phone)):
                findings.append(f"{rel}:{number}: {kind}")
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--deny-file", type=Path, required=True)
    args = parser.parse_args(argv)

    deny = load_deny(args.deny_file)
    findings = scan(args.directory.resolve(), deny)
    for finding in findings:
        print(finding)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())

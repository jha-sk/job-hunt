# job-hunt

A daily job-search pipeline. It collects fresh postings from public sources, decides
which ones are eligible, uses free-tier LLMs to extract structured facts from each
job description, scores the result with deterministic rules, and emails a digest.
It runs unattended on GitHub Actions.

## Architecture

```
  sources (job boards, feeds)
          |
          v
  eligibility filter  --->  drop: out of scope, excluded, already seen
          |
          v
  free-LLM extraction   tiered providers, tried in order
          |             a tier failing moves to the next; never downgrades
          v
  deterministic fit     rules and weights, no LLM in the scoring step
          |
          v
  daily digest          email to the recipient, state saved to the data repo
```

## Policy

- **No paid API.** Only free tiers are used. A run that exhausts every free tier
  stops and reports, rather than falling back to a paid model.
- **No downgrade.** Extraction tiers are tried from the strongest model down. A
  weaker model is never substituted silently for a stronger one in a result that
  was meant for the stronger one.
- **No fabricated resume claims.** Anything shown to a recruiter must trace back to
  the user's own profile and documents. Missing evidence is reported as missing.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/jobhunt/` | Pipeline package (`jobhunt` console script) |
| `config/profile.example.yaml` | Template for the private profile |
| `scripts/leak_scan.py` | Stdlib scanner for personal data before publishing |
| `.github/workflows/` | `daily.yml` (scheduled run), `ci.yml` (tests, lint, leak scan) |
| `tests/` | Pytest suite (`asyncio_mode = auto`) |

Personal material (profile, resume, run state, generated outputs) lives in a
separate **private data repository**, never in this one. The pipeline checks it out
into `data-private/` at run time. Its layout is:

```
data-private/
  profile.yaml      your profile (copy of config/profile.example.yaml, filled in)
  resume/           source resume material
  state/            run state, committed back after each daily run
```

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check
uv run python scripts/leak_scan.py . --deny-file path/to/deny.txt
```

For local runs, create a `.env` file in the repo root (git-ignored) with:

```
GEMINI_API_KEY=
GROQ_API_KEY=
OPENROUTER_API_KEY=
OPENCODE_ZEN_API_KEY=
SAMBANOVA_API_KEY=
NVIDIA_API_KEY=
CF_ACCOUNT_ID=
CF_API_TOKEN=
GMAIL_ADDRESS=
GMAIL_APP_PASSWORD=
DIGEST_RECIPIENT_EMAIL=
```

Each key is optional for a single provider, but the extraction tiers only use the
providers whose keys are set.

## GitHub Actions

Both workflows read secrets through `env:` only.

| Secret | Used by |
| --- | --- |
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENCODE_ZEN_API_KEY`, `SAMBANOVA_API_KEY`, `NVIDIA_API_KEY` | free-tier LLM providers |
| `CF_ACCOUNT_ID`, `CF_API_TOKEN` | Cloudflare Workers AI |
| `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD` | sending the digest |
| `DIGEST_RECIPIENT_EMAIL` | digest recipient |
| `DATA_REPO_PAT` | checking out and committing to the private data repo |
| `JOBHUNT_REDACT` | newline-separated strings (name, phone, email, ...) redacted from LLM prompts and the digest |
| `LEAK_DENY` | newline-separated strings CI must never publish |

`daily.yml` runs at 01:30 UTC and on manual dispatch (`dry_run` input).
`ci.yml` runs on every push and pull request.

## Leak scan

`scripts/leak_scan.py <dir> --deny-file <path>` reports, as `path:line: kind`:

- strings from the deny file (case-insensitive),
- email addresses (except `@example.com` and GitHub noreply addresses),
- phone numbers (Indian mobile numbers and E.164 `+<country><digits>`),
- `*.db` and `*.sqlite` files.

It skips `.git/`, `.venv/`, `.superpowers/`, `__pycache__/` and anything `.gitignore`
excludes. It exits 1 if anything is found.

## Status

Milestone 1 (daily pipeline core) covers sourcing, eligibility, extraction, fit
scoring, the digest and the scheduled workflow. Tailoring, resume writing, research,
Telegram notifications and auto-apply come in later milestones.

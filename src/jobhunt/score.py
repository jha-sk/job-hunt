"""JD fact extraction (LLM, facts only) and deterministic fit scoring (code)."""

import re
from typing import Literal

from pydantic import BaseModel

from jobhunt.llm.router import Router
from jobhunt.models import Job, Profile

MAX_DESC_CHARS = 12_000
WEIGHTS = {"strong": 1.0, "working": 0.7, "exposure": 0.3}

# Small profile-independent alias table: variant -> canonical (both lowercase).
SKILL_ALIASES = {
    "golang": "go",
    "postgres": "postgresql",
    "js": "javascript",
    "ts": "typescript",
    "k8s": "kubernetes",
    "node": "node.js",
    "nodejs": "node.js",
    "apache spark": "spark",
}


class JDFacts(BaseModel):
    must_haves: list[str]
    nice_to_haves: list[str]
    years_min: float | None
    remote_scope: Literal[
        "worldwide", "india_ok", "region_restricted", "onsite", "unknown"
    ]
    onsite_city: str | None
    salary_text: str | None
    seniority: Literal["intern", "junior", "mid", "senior", "staff_plus", "unknown"]


class FitResult(BaseModel):
    score: int
    matched: list[str]
    missing: list[str]
    flags: list[str] = []


def normalize_skill(s: str) -> str:
    """Lowercase, strip punctuation (keeping . + #), collapse spaces, apply alias table."""
    s = re.sub(r"[^a-z0-9.+# ]", "", s.lower().replace("/", " ").replace("-", " "))
    s = re.sub(r"\s+", " ", s).strip(" .")
    return SKILL_ALIASES.get(s, s)


_PROMPT = """You extract facts from a job description. Do not judge or score the candidate fit.
Respond with strict JSON only, matching the JDFacts schema below. Rules:
- must_haves: ONLY skills/technologies the posting explicitly requires (required / must have / "X+ years of ...").
  Use short normalized names such as "Python", "PostgreSQL", "Kubernetes". Skills offered as alternatives
  ("Java, Go, or similar") are not must_haves.
- nice_to_haves: skills described as bonus / preferred / nice to have / "even better if".
- years_min: minimum years of experience required as a number, or null.
- remote_scope: "worldwide" (remote, hiring anywhere), "india_ok" (remote and India explicitly eligible),
  "region_restricted" (remote but limited to certain countries, regions or time zones),
  "onsite" (office or hybrid), "unknown".
- onsite_city: the office city when onsite or hybrid, else null.
- salary_text: the compensation text exactly as written, else null.
- seniority: one of intern, junior, mid, senior, staff_plus, unknown.
- Use null when unknown; never guess.

Job title: {title}
Company: {company}
Location: {location}
Listed salary: {salary}

Job description:
{description}
"""


async def extract(job: Job, router: Router, deadline: float | None = None) -> JDFacts:
    prompt = _PROMPT.format(
        title=job.title,
        company=job.company,
        location=job.location,
        salary=job.salary_text or "null",
        description=job.description[:MAX_DESC_CHARS],
    )
    extra = {} if deadline is None else {"deadline": deadline}
    out = await router.structured("B", prompt, JDFacts, **extra)
    assert isinstance(out, JDFacts)
    return out


def _weight(requirement: str, profile: Profile) -> float:
    req = requirement.lower()
    req_norm = normalize_skill(requirement)
    best = 0.0
    for skill in profile.skills:
        for term in [skill.name, *skill.aliases]:
            t = term.lower()
            if req_norm == normalize_skill(term) or re.search(
                rf"(?<!\w){re.escape(t)}(?!\w)", req
            ):
                best = max(best, WEIGHTS[skill.level])
    return best


def _mean(weights: list[float], empty: float = 1.0) -> float:
    return sum(weights) / len(weights) if weights else empty


def fit(facts: JDFacts, profile: Profile) -> FitResult:
    """Empty must side is neutral (0.5) and flagged; empty nice side counts 1.0."""
    must = [(m, _weight(m, profile)) for m in facts.must_haves]
    nice = [_weight(n, profile) for n in facts.nice_to_haves]
    score = round(
        100 * (0.8 * _mean([w for _, w in must], empty=0.5) + 0.2 * _mean(nice))
    )
    return FitResult(
        score=score,
        matched=[m for m, w in must if w > 0],
        missing=[m for m, w in must if w == 0],
        flags=[] if must else ["no_explicit_requirements"],
    )

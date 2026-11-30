from jobhunt.models import Job, Profile, Skill
from jobhunt.score import JDFacts, extract, fit


def _profile(*skills: Skill) -> Profile:
    return Profile(
        years=2,
        title_include=[],
        title_exclude=[],
        onsite_cities=[],
        floor_inr_lpa=10,
        floor_usd=10000,
        exclude_companies=[],
        skills=list(skills),
    )


def _facts(must, nice=()) -> JDFacts:
    return JDFacts(
        must_haves=list(must),
        nice_to_haves=list(nice),
        years_min=None,
        remote_scope="unknown",
        onsite_city=None,
        salary_text=None,
        seniority="unknown",
    )


def test_fit_math():
    p = _profile(Skill(name="Go", level="strong"))
    r = fit(_facts(["Go", "Kafka"]), p)
    assert r.score == 60
    assert r.matched == ["Go"]
    assert r.missing == ["Kafka"]

    p = _profile(
        Skill(name="Python", level="strong"),
        Skill(name="React", level="working"),
        Skill(name="Rust", level="working"),
    )
    r = fit(_facts(["Python", "React"], ["Rust"]), p)
    assert r.score == round(100 * (0.8 * 0.85 + 0.2 * 0.7)) == 82


def test_fit_aliases_word_boundary_and_exposure():
    p = _profile(
        Skill(name="PostgreSQL", aliases=["Postgres"], level="strong"),
        Skill(name="Go", level="exposure"),
    )
    r = fit(_facts(["postgres", "Google Cloud", "Golang"]), p)
    # "Go" must not match inside "Google"; "Golang" matches via the alias table
    assert r.matched == ["postgres", "Golang"]
    assert r.missing == ["Google Cloud"]
    assert fit(_facts(["Go"]), p).score == round(100 * (0.8 * 0.3 + 0.2))


def test_fit_empty_must_is_neutral_and_flagged():
    r = fit(_facts([]), _profile())
    assert r.score == 60  # 0.8 * 0.5 + 0.2 * 1.0
    assert r.flags == ["no_explicit_requirements"]
    p = _profile(Skill(name="Go", level="strong"))
    r = fit(_facts([], ["Go"]), p)
    assert r.score == 60 and r.flags == ["no_explicit_requirements"]
    assert fit(_facts(["Go"]), p).flags == []


class FakeRouter:
    def __init__(self):
        self.calls = []

    async def structured(self, tier, prompt, schema):
        self.calls.append((tier, prompt, schema))
        return _facts(["Go"])


async def test_extract_uses_tier_b():
    router = FakeRouter()
    job = Job(
        id="1",
        source="s",
        company="Acme",
        title="Backend Engineer",
        url="u",
        location="Remote",
        description="x" * 20000,
    )
    out = await extract(job, router)
    assert out.must_haves == ["Go"]
    ((tier, prompt, schema),) = router.calls
    assert tier == "B" and schema is JDFacts
    assert "x" * 12000 in prompt and "x" * 12001 not in prompt
    assert "must_haves" in prompt and "null" in prompt

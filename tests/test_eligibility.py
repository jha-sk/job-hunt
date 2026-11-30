from pathlib import Path

import pytest
import yaml

from jobhunt.config import load_profile
from jobhunt.eligibility import check
from jobhunt.models import Eligibility, Job

ROOT = Path(__file__).resolve().parents[1]
FX = {"USD": 1.0, "INR": 88.0, "EUR": 0.92, "GBP": 0.79}
PROFILE = load_profile(ROOT / "config" / "profile.example.yaml")
CASES = yaml.safe_load(
    (ROOT / "tests" / "fixtures" / "eligibility_cases.yaml").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_fixture_cases(case):
    job = Job(**case["job"])
    verdict, reasons = check(job, PROFILE, FX)
    assert verdict == Eligibility(case["expect"])
    assert reasons == sorted(case["reasons"])


# --- recheck: apply LLM-extracted facts on top of the regex verdict ---
from jobhunt.eligibility import recheck
from jobhunt.score import JDFacts


def _facts(**kw) -> JDFacts:
    base = {
        "must_haves": [],
        "nice_to_haves": [],
        "years_min": None,
        "remote_scope": "unknown",
        "onsite_city": None,
        "salary_text": None,
        "seniority": "unknown",
    }
    base.update(kw)
    return JDFacts(**base)


def _job(**kw) -> Job:
    base = {
        "id": "x",
        "source": "t",
        "company": "Acme",
        "title": "Backend Engineer",
        "url": "https://example.com/x",
        "location": "Remote",
        "remote": True,
        "description": "Build services.",
    }
    base.update(kw)
    return Job(**base)


def test_recheck_baseline_matches_check():
    job = _job()
    assert recheck(job, _facts(), PROFILE, FX) == check(job, PROFILE, FX)


def test_recheck_region_restricted():
    v, r = recheck(_job(), _facts(remote_scope="region_restricted"), PROFILE, FX)
    assert v == Eligibility.INELIGIBLE
    assert "remote_region_restricted" in r


def test_recheck_years_over_and_stretch():
    v, r = recheck(_job(), _facts(years_min=5), PROFILE, FX)
    assert v == Eligibility.INELIGIBLE and "years_over" in r
    v, r = recheck(_job(), _facts(years_min=3), PROFILE, FX)
    assert v == Eligibility.STRETCH and "years_stretch" in r
    v, r = recheck(_job(), _facts(years_min=2), PROFILE, FX)
    assert v == Eligibility.ELIGIBLE


def test_recheck_salary_below_floor():
    v, r = recheck(_job(), _facts(salary_text="$5,000 - $8,000 per year"), PROFILE, FX)
    assert v == Eligibility.INELIGIBLE and "pay_below_floor" in r
    v, r = recheck(_job(), _facts(salary_text="$50,000 - $80,000 per year"), PROFILE, FX)
    assert v == Eligibility.ELIGIBLE and "pay_below_floor" not in r


def test_recheck_ncr_onsite_city_removes_outside_ncr():
    job = _job(location="Hybrid", remote=False, title="Backend Engineer")
    r0 = check(job, PROFILE, FX)[1]
    assert "onsite_outside_ncr" in r0
    v, r = recheck(job, _facts(remote_scope="onsite", onsite_city="gurugram"), PROFILE, FX)
    assert "onsite_outside_ncr" not in r
    assert v == Eligibility.ELIGIBLE


def test_recheck_worldwide_or_india_ok_clears_region_flags():
    job = _job(description="Remote, US only.", location="Remote")
    assert "remote_region_restricted" in check(job, PROFILE, FX)[1]
    for scope in ("worldwide", "india_ok"):
        v, r = recheck(job, _facts(remote_scope=scope), PROFILE, FX)
        assert "remote_region_restricted" not in r
        assert v == Eligibility.ELIGIBLE
    onsite = _job(location="Hybrid, Berlin", remote=False)
    assert "onsite_outside_ncr" in check(onsite, PROFILE, FX)[1]
    assert "onsite_outside_ncr" not in recheck(onsite, _facts(remote_scope="worldwide"), PROFILE, FX)[1]


def test_rescuable_only_for_location_reasons():
    from jobhunt.eligibility import rescuable

    assert rescuable(["onsite_outside_ncr", "pay_unknown"])
    assert rescuable(["remote_region_restricted"])
    assert not rescuable(["onsite_outside_ncr", "years_over"])
    assert not rescuable(["pay_unknown"])
    assert not rescuable([])


def test_recheck_onsite_city_outside_ncr_is_ineligible():
    job = _job(location="", remote=None, description="Onsite role.")
    v, r = recheck(job, _facts(remote_scope="onsite", onsite_city="Bangalore"), PROFILE, FX)
    assert v == Eligibility.INELIGIBLE and "onsite_outside_ncr" in r
    v, r = recheck(job, _facts(remote_scope="onsite", onsite_city="Noida"), PROFILE, FX)
    assert "onsite_outside_ncr" not in r

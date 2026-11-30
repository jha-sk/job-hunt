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

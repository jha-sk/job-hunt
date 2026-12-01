import pytest
from pydantic import ValidationError

from jobhunt.config import load_profile


def test_load_example_profile(repo_root):
    profile = load_profile(repo_root / "config" / "profile.example.yaml")

    assert profile.floor_inr_lpa == 16.0
    assert profile.floor_usd == 18000
    assert "Gurugram" in profile.onsite_cities
    assert "Accenture" in profile.exclude_companies


def test_profile_rejects_unknown_skill_level(tmp_path):
    path = tmp_path / "profile.yaml"
    path.write_text(
        """
years: 2.0
title_include: ["software engineer"]
title_exclude: ["senior"]
onsite_cities: ["Gurugram"]
floor_inr_lpa: 16.0
floor_usd: 18000
exclude_companies: []
skills:
  - name: Go
    aliases: [golang]
    level: "expert"
"""
    )

    with pytest.raises(ValidationError):
        load_profile(path)


def test_save_run_constraints_roundtrip(repo_root, tmp_path):
    from jobhunt.config import load_profile, save_run_constraints

    original = load_profile(repo_root / "config" / "profile.example.yaml")
    path = tmp_path / "profile.yaml"
    path.write_text(
        (repo_root / "config" / "profile.example.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    save_run_constraints(path, floor_inr_lpa=15.5, floor_usd=20000)
    updated = load_profile(path)

    assert updated.floor_inr_lpa == 15.5
    assert updated.floor_usd == 20000
    assert updated.onsite_cities == original.onsite_cities
    assert updated.skills == original.skills
    assert updated.years == original.years
    assert updated.exclude_companies == original.exclude_companies


def test_profile_rejects_nonpositive_floor(tmp_path):
    from jobhunt.models import Profile

    base = {
        "years": 2.0,
        "title_include": [],
        "title_exclude": [],
        "onsite_cities": [],
        "floor_inr_lpa": 16.0,
        "floor_usd": 18000,
        "exclude_companies": [],
        "skills": [],
    }
    Profile.model_validate(base)  # valid baseline
    for field, bad in [("floor_inr_lpa", 0), ("floor_usd", -1), ("years", 0)]:
        with pytest.raises(ValidationError):
            Profile.model_validate({**base, field: bad})

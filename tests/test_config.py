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

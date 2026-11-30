from pathlib import Path

import yaml

from jobhunt.models import Profile


def load_profile(path: Path) -> Profile:
    with path.open(encoding="utf-8") as fh:
        return Profile.model_validate(yaml.safe_load(fh))


def save_run_constraints(path: Path, floor_inr_lpa: float, floor_usd: float) -> None:
    """Update only floor_inr_lpa and floor_usd in an existing profile YAML."""
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    data["floor_inr_lpa"] = floor_inr_lpa
    data["floor_usd"] = floor_usd
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

from pathlib import Path

import yaml

from jobhunt.models import Profile


def load_profile(path: Path) -> Profile:
    with path.open(encoding="utf-8") as fh:
        return Profile.model_validate(yaml.safe_load(fh))


def save_run_constraints(path: Path, floor_inr_lpa: float, floor_usd: float) -> None:
    data = {"floor_inr_lpa": floor_inr_lpa, "floor_usd": floor_usd}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")

import os
from pathlib import Path


def data_dir() -> Path:
    """Private data directory: $JOBHUNT_DATA_DIR, else ./data-private relative to the CWD."""
    return Path(os.environ.get("JOBHUNT_DATA_DIR", "data-private"))


def admitted_path(base: Path | None = None) -> Path:
    return (base if base is not None else data_dir()) / "state" / "admitted.json"

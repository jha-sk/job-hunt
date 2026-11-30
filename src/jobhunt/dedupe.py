import re

from jobhunt.models import Job

_SUFFIXES = {"inc", "ltd", "pvt", "llc", "technologies"}
_REMOTE_WORDS = ("remote", "anywhere", "worldwide")


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def _company(name: str) -> str:
    words = _words(name)
    kept = [w for w in words if w not in _SUFFIXES]
    # collapse whitespace/punctuation so "Scale AI" == "scaleai" == "Scale-AI";
    # if stripping suffixes empties the name (e.g. "Ltd"), keep the original words
    return "".join(kept or words)


def _title(title: str) -> str:
    return " ".join("senior" if w == "sr" else w for w in _words(title))


def _location_bucket(job: Job) -> str:
    loc = job.location.strip().lower()
    if job.remote or any(w in loc for w in _REMOTE_WORDS):
        return "remote"
    city = " ".join(_words(loc.split(",")[0]))
    return city or "unknown"


def key(job: Job) -> str:
    """Cross-source dedupe key: normalized company | title | location bucket."""
    return f"{_company(job.company)}|{_title(job.title)}|{_location_bucket(job)}"

from jobhunt.sources.ashby import Ashby
from jobhunt.sources.base import HarvestReport, Source, SourceResult, harvest
from jobhunt.sources.greenhouse import Greenhouse
from jobhunt.sources.himalayas import Himalayas
from jobhunt.sources.hn import HackerNews
from jobhunt.sources.jobicy import Jobicy
from jobhunt.sources.lever import Lever
from jobhunt.sources.remoteok import RemoteOK
from jobhunt.sources.remotive import Remotive
from jobhunt.sources.wwr import WeWorkRemotely

__all__ = ["HarvestReport", "Source", "SourceResult", "all_sources", "harvest"]


def all_sources(boards: dict) -> list[Source]:
    """Per-board ATS sources (from boards.yaml) plus the aggregator feeds."""
    boards = boards or {}
    srcs: list[Source] = []
    for cls, key in ((Greenhouse, "greenhouse"), (Lever, "lever"), (Ashby, "ashby")):
        srcs += [cls(slug) for slug in boards.get(key) or []]
    srcs += [
        Remotive(),
        RemoteOK(),
        Himalayas(),
        Jobicy(),
        WeWorkRemotely(),
        HackerNews(),
    ]
    return srcs

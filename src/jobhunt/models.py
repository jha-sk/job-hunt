from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Job(BaseModel):
    id: str  # sha1 of source + url
    source: str
    company: str
    title: str
    url: str
    location: str
    remote: bool | None = None
    description: str
    posted_at: datetime | None = None
    salary_text: str | None = None


class Eligibility(StrEnum):
    ELIGIBLE = "ELIGIBLE"
    STRETCH = "STRETCH"
    INELIGIBLE = "INELIGIBLE"


class Skill(BaseModel):
    name: str
    aliases: list[str] = []
    level: Literal["strong", "working", "exposure"]


class Profile(BaseModel):
    years: float = Field(gt=0)
    title_include: list[str]  # regex
    title_exclude: list[str]  # regex
    onsite_cities: list[str]
    floor_inr_lpa: float = Field(gt=0)
    floor_usd: float = Field(gt=0)
    exclude_companies: list[str]
    skills: list[Skill]

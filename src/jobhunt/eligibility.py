import re

from jobhunt.models import Eligibility, Job, Profile
from jobhunt.pay import parse_salary, passes_floor

YEARS_RE = re.compile(r"(\d+)\s*\+?\s*(?:-\s*\d+\s*)?years?", re.IGNORECASE)
REMOTE_RE = re.compile(r"\b(remote|work from home|wfh|anywhere)\b", re.IGNORECASE)
ONSITE_RE = re.compile(r"\b(onsite|on-site|in-office|hybrid)\b", re.IGNORECASE)
RESTRICTED_RE = re.compile(
    r"US only|must be (based|located) in (the )?(US|USA|United States|UK|EU|Europe|Canada)"
    r"|US time ?zones? only|authorized to work in the (US|UK|EU)",
    re.IGNORECASE,
)
INDIA_OK_RE = re.compile(
    r"\b(India|worldwide|global|anywhere|APAC|Asia|EOR|Deel|Remote\.com|Oyster)\b",
    re.IGNORECASE,
)
VISA_RE = re.compile(r"visa sponsorship", re.IGNORECASE)

INELIGIBLE_CODES = {
    "title_excluded",
    "title_not_target",
    "years_over",
    "onsite_outside_ncr",
    "remote_region_restricted",
    "visa_required",
    "pay_below_floor",
    "company_excluded",
}


def _has_ncr_city(location: str, profile: Profile) -> bool:
    loc = location.lower()
    return any(city.lower() in loc for city in profile.onsite_cities)


def _india_located(location: str, profile: Profile) -> bool:
    return "india" in location.lower() or _has_ncr_city(location, profile)


def check(
    job: Job, profile: Profile, fx: dict[str, float]
) -> tuple[Eligibility, list[str]]:
    reasons: set[str] = set()

    # Title: exclude wins; otherwise an include match is required.
    if any(re.search(p, job.title, re.IGNORECASE) for p in profile.title_exclude):
        reasons.add("title_excluded")
    elif not any(re.search(p, job.title, re.IGNORECASE) for p in profile.title_include):
        reasons.add("title_not_target")

    # Company: case-insensitive substring match.
    company = job.company.lower()
    if any(name.lower() in company for name in profile.exclude_companies):
        reasons.add("company_excluded")

    # Years: the maximum number quoted anywhere in the description.
    years = [int(m.group(1)) for m in YEARS_RE.finditer(job.description)]
    if years:
        top = max(years)
        if top >= 5:
            reasons.add("years_over")
        elif top >= 3:
            reasons.add("years_stretch")

    # Location and remote mode.
    text = f"{job.title}\n{job.location}\n{job.description}"
    remote = job.remote is True or bool(REMOTE_RE.search(text))
    onsite = bool(ONSITE_RE.search(text)) or (
        job.remote is False and bool(job.location.strip())
    )
    if onsite and job.remote is not True:
        if not _has_ncr_city(job.location, profile):
            reasons.add("onsite_outside_ncr")
        if VISA_RE.search(job.description) and not _india_located(
            job.location, profile
        ):
            reasons.add("visa_required")
    elif remote:
        if RESTRICTED_RE.search(text) and not INDIA_OK_RE.search(text):
            reasons.add("remote_region_restricted")
    else:
        reasons.add("location_unclear")

    # Pay: the salary field wins over the description when it is set.
    rng = (
        parse_salary(job.salary_text)
        if job.salary_text
        else parse_salary(job.description)
    )
    status = passes_floor(rng, profile, fx)
    if status == "fail":
        reasons.add("pay_below_floor")
    elif status == "unknown":
        reasons.add("pay_unknown")

    if reasons & INELIGIBLE_CODES:
        verdict = Eligibility.INELIGIBLE
    elif "years_stretch" in reasons:
        verdict = Eligibility.STRETCH
    else:
        verdict = Eligibility.ELIGIBLE
    return verdict, sorted(reasons)

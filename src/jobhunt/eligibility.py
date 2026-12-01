import re
from typing import TYPE_CHECKING

from jobhunt.models import Eligibility, Job, Profile
from jobhunt.pay import parse_salary, passes_floor

if TYPE_CHECKING:
    from jobhunt.score import JDFacts

YEARS_RE = re.compile(r"(\d+)\s*\+?\s*(?:-\s*\d+\s*)?years?", re.IGNORECASE)
EXPERIENCE_RE = re.compile(r"\b(?:experience\w*|exp)\b", re.IGNORECASE)
REMOTE_RE = re.compile(r"\b(remote|work from home|wfh|anywhere|distributed)\b", re.IGNORECASE)
ONSITE_RE = re.compile(r"\b(onsite|on-site|in-office|hybrid)\b", re.IGNORECASE)
RESTRICTED_RE = re.compile(
    r"\bUS only\b"
    r"|\bmust be (based|located) in (the )?(US|USA|United States|UK|EU|Europe|Canada)\b"
    r"|\bUS time ?zones? only\b"
    r"|\bauthorized to work in the (US|UK|EU)\b",
    re.IGNORECASE,
)
INDIA_OK_RE = re.compile(
    r"\b(India|worldwide|global|anywhere|APAC|Asia|EOR|Deel|Remote\.com|Oyster)\b",
    re.IGNORECASE,
)
# A region qualifier in the title/location of a remote job restricts it unless an India-OK term is present.
REGION_RE = re.compile(
    r"(?-i:\bUS\b)|\bU\.S\.|\bUSA\b|\bUnited States\b|\bCanada\b|\bUK\b|\bUnited Kingdom\b"
    r"|\bEU\b|\bEurope\b|\bEMEA\b|\bLATAM\b|\bLatin America\b|\bAmericas\b|\bNorth America\b",
    re.IGNORECASE,
)
# Words that can sit beside "Remote" in a location without naming a place.
LOCATION_NOISE_RE = re.compile(
    r"\b(remote|remotely|hybrid|onsite|on-site|work from home|wfh|distributed|anywhere|full[- ]?time|"
    r"part[- ]?time|contract|flexible|hq|or|and|in|from|the|only|first|friendly|eligible|based|"
    r"permanent|office|team|role)\b",
    re.IGNORECASE,
)
INDIAN_CITY_RE = re.compile(
    r"\b(bangalore|bengaluru|mumbai|pune|hyderabad|chennai|kolkata|ahmedabad|jaipur|kochi|indore)\b",
    re.IGNORECASE,
)
PLACEHOLDER_LOCATIONS = {
    "", "na", "n/a", "tbd", "tba", "-", "none", "unknown", "multiple locations", "various",
    "multiple", "india", "republic of india",
}  # "india" is a country with no city: no mode signal, so it stays location_unclear
VISA_RE = re.compile(r"visa sponsorship", re.IGNORECASE)
SENTENCE_BREAK = re.compile(r"[.!?;\n]")
CONTEXT_CHARS = 40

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


RESCUE_CODES = {"onsite_outside_ncr", "remote_region_restricted"}


def rescuable(reasons: list[str]) -> bool:
    """Ineligible only for location reasons that LLM-extracted facts could overturn."""
    blocking = set(reasons) & INELIGIBLE_CODES
    return bool(blocking) and blocking <= RESCUE_CODES


def _has_ncr_city(location: str, profile: Profile) -> bool:
    loc = location.lower()
    return any(city.lower() in loc for city in profile.onsite_cities)


def _location_text(location: str) -> str:
    """The location when it names a place; empty for placeholders and country-only India."""
    loc = location.strip()
    return "" if loc.lower().strip(" .") in PLACEHOLDER_LOCATIONS else loc


def _india_located(location: str, profile: Profile) -> bool:
    return "india" in location.lower() or _has_ncr_city(location, profile)


def _experience_years(description: str) -> list[int]:
    """Years quoted in an experience context.

    Counts "N years" only when experience/exp appears in the same sentence within CONTEXT_CHARS
    of the number (so "3+ years of backend experience" counts, "12 years of operating history"
    does not). A range counts by its lower bound.
    """
    found = []
    for m in YEARS_RE.finditer(description):
        before = description[max(0, m.start() - CONTEXT_CHARS) : m.start()]
        after = description[m.end() : m.end() + CONTEXT_CHARS]
        local = SENTENCE_BREAK.split(before)[-1] + SENTENCE_BREAK.split(after)[0]
        if EXPERIENCE_RE.search(local):
            found.append(int(m.group(1)))
    return found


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

    # Years: the maximum experience-context number in the description.
    years = _experience_years(job.description)
    if years:
        top = max(years)
        if top >= 5:
            reasons.add("years_over")
        elif top >= 3:
            reasons.add("years_stretch")

    # Mode: title, location and job.remote decide first; the description only when they are silent.
    # When signals conflict, remote wins.
    # A stated place (not a placeholder) is itself an onsite/hybrid signal.
    loc = _location_text(job.location)
    head = f"{job.title}\n{job.location}"
    if job.remote is True or REMOTE_RE.search(head):
        mode = "remote"
    elif loc or ONSITE_RE.search(head):
        mode = "onsite"
    elif REMOTE_RE.search(job.description):
        mode = "remote"
    elif ONSITE_RE.search(job.description):
        mode = "onsite"
    else:
        mode = None

    text = f"{job.title}\n{job.location}\n{job.description}"
    if mode == "onsite":
        # A blank location falls back to the title and description; a stated location is authoritative.
        place = loc if loc else f"{job.title}\n{job.description}"
        if not _has_ncr_city(place, profile):
            reasons.add("onsite_outside_ncr")
        if VISA_RE.search(job.description) and not _india_located(
            job.location, profile
        ):
            reasons.add("visa_required")
    elif mode == "remote":
        restricted_text = RESTRICTED_RE.search(text) and not INDIA_OK_RE.search(text)
        restricted_head = REGION_RE.search(head) and not INDIA_OK_RE.search(head)
        # A place named beside "remote" (e.g. "Remote | The Netherlands") restricts it unless India-OK.
        leftover = re.sub(r"[\W\d_]+", " ", LOCATION_NOISE_RE.sub(" ", loc)).strip()
        restricted_place = (
            bool(leftover)
            and not INDIA_OK_RE.search(head)
            and not INDIAN_CITY_RE.search(loc)
            and not _has_ncr_city(loc, profile)
        )
        if restricted_text or restricted_head or restricted_place:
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

    return _verdict(reasons), sorted(reasons)


def _verdict(reasons: set[str]) -> Eligibility:
    if reasons & INELIGIBLE_CODES:
        return Eligibility.INELIGIBLE
    if "years_stretch" in reasons:
        return Eligibility.STRETCH
    return Eligibility.ELIGIBLE


def recheck(
    job: Job, facts: "JDFacts", profile: Profile, fx: dict[str, float]
) -> tuple[Eligibility, list[str]]:
    """Re-evaluate eligibility with LLM-extracted facts layered over the regex verdict."""
    _, base = check(job, profile, fx)
    reasons = set(base)

    if facts.remote_scope == "region_restricted":
        reasons.add("remote_region_restricted")
    if facts.years_min is not None:
        if facts.years_min >= 5:
            reasons.add("years_over")
            reasons.discard("years_stretch")
        elif facts.years_min >= 3 and "years_over" not in reasons:
            reasons.add("years_stretch")
    if facts.salary_text:
        status = passes_floor(parse_salary(facts.salary_text), profile, fx)
        if status == "fail":
            reasons.add("pay_below_floor")
        elif status == "pass":
            reasons.discard("pay_unknown")
    if facts.onsite_city and _has_ncr_city(facts.onsite_city, profile):
        reasons.discard("onsite_outside_ncr")
    if (
        facts.remote_scope == "onsite"
        and facts.onsite_city
        and not _has_ncr_city(facts.onsite_city, profile)
    ):
        reasons.add("onsite_outside_ncr")
    if facts.remote_scope in ("worldwide", "india_ok"):
        reasons -= {"onsite_outside_ncr", "remote_region_restricted"}
    return _verdict(reasons), sorted(reasons)

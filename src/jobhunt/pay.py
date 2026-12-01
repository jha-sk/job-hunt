import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
import yaml

from jobhunt.models import Profile

FX_URL = "https://open.er-api.com/v6/latest/USD"
FX_FALLBACK_PATH = Path(__file__).resolve().parents[2] / "config" / "fx_fallback.yaml"
HOURS_PER_YEAR = 2080
LAKH = 1e5
INR_TAX_CUTOFF = 1_200_000  # 12 lakh: 87A rebate threshold on taxable income
PERIOD_FACTOR = {"year": 1, "month": 12, "hour": HOURS_PER_YEAR}

# (band width, rate) for the new tax regime slabs, in INR
_SLABS = [
    (400_000, 0.00),
    (400_000, 0.05),
    (400_000, 0.10),
    (400_000, 0.15),
    (400_000, 0.20),
    (400_000, 0.25),
    (math.inf, 0.30),
]


@dataclass(frozen=True)
class PayRange:
    min: float | None
    max: float | None
    currency: str
    period: Literal["year", "month", "hour"]


_NUMBER = re.compile(
    r"(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:(LPA|lakhs?|L|k|crore|Cr)(?![A-Za-z]))?",
    re.IGNORECASE,
)
_UNIT = {"lpa": LAKH, "lakh": LAKH, "lakhs": LAKH, "l": LAKH, "k": 1e3, "cr": 1e7, "crore": 1e7}
_INR_UNITS = {"lpa", "lakh", "lakhs", "l", "cr", "crore"}  # units that only make sense in INR
_PARENS = re.compile(r"\([^)]*\)")
# Date-like tokens only: "FY26", "FY 2026-27". Bare 4-digit numbers stay (they may be salaries).
_FY = re.compile(r"\bFY\s*(?:\d{4}|\d{2})(?:\s*[-–/]\s*\d{2,4})?\b", re.IGNORECASE)
# Year ranges such as "2026-27" or "2026–2027", unless a currency precedes or a pay period/unit follows.
_YEAR_RANGE = re.compile(
    r"\b(?:19|20)\d{2}\s*[-–/]\s*(?:19|20)?\d{2}\b"
    r"(?!\s*(?:/|per\b|LPA\b|lakhs?\b|crore\b|Cr\b|L\b|k\b))",
    re.IGNORECASE,
)
_CURRENCY_BEFORE = re.compile(r"(?:₹|\$|€|£|\b(?:rs|inr|usd|eur|gbp))\s*$", re.IGNORECASE)


def _blank(pattern: re.Pattern[str], text: str, keep_if_currency: bool) -> str:
    """Replace matches with spaces (same length, so offsets stay valid)."""

    def repl(m: re.Match[str]) -> str:
        if keep_if_currency and _CURRENCY_BEFORE.search(text[: m.start()]):
            return m.group()
        return " " * len(m.group())

    return pattern.sub(repl, text)
_CURRENCY = [
    ("INR", re.compile(r"₹|\b(?:rs|inr)\b", re.IGNORECASE)),
    ("USD", re.compile(r"\$|\busd\b", re.IGNORECASE)),
    ("EUR", re.compile(r"€|\beur\b", re.IGNORECASE)),
    ("GBP", re.compile(r"£|\bgbp\b", re.IGNORECASE)),
]


def parse_salary(text: str | None) -> PayRange | None:
    if not text:
        return None
    # Blank out parenthesised notes and year tokens, keeping offsets, so they yield no numbers.
    clean = _blank(_PARENS, text, keep_if_currency=False)
    clean = _blank(_YEAR_RANGE, clean, keep_if_currency=True)
    clean = _blank(_FY, clean, keep_if_currency=False)
    matches = list(_NUMBER.finditer(clean))
    if not matches:
        return None
    numbers = [(float(m.group(1).replace(",", "")), m.group(2)) for m in matches]
    # Pick the currency mentioned closest to the first number.
    first = matches[0].start()
    candidates = [(abs(m.start() - first), code) for code, pat in _CURRENCY for m in pat.finditer(clean)]
    currency = min(candidates)[1] if candidates else None
    # A unit given once ("18-24 LPA") applies to every number that lacks one.
    unit = next((u for _, u in reversed(numbers) if u), None)
    if currency is None:
        if unit is None or unit.lower() not in _INR_UNITS:
            return None
        currency = "INR"
    scale = _UNIT[unit.lower()] if unit else 1.0
    values = sorted(v * scale for v, _ in numbers)
    if re.search(r"hour|/\s*h(?:r)?\b", text, re.IGNORECASE):
        period = "hour"
    elif re.search(r"month|/\s*mo\b", text, re.IGNORECASE):
        period = "month"
    else:
        period = "year"
    return PayRange(values[0], values[-1], currency, period)


def to_annual(r: PayRange, fx: dict[str, float]) -> tuple[float | None, float | None, str]:
    """Annualise a range: INR stays in INR, everything else converts to USD."""
    if r.currency != "INR" and r.currency not in fx:
        return None, None, r.currency
    factor = PERIOD_FACTOR[r.period]
    lo = None if r.min is None else r.min * factor
    hi = None if r.max is None else r.max * factor
    if r.currency == "INR":
        return lo, hi, "INR"
    per_usd = fx[r.currency]
    return (
        None if lo is None else lo / per_usd,
        None if hi is None else hi / per_usd,
        "USD",
    )


def _slab_tax(income: float) -> float:
    tax, lower = 0.0, 0.0
    for width, rate in _SLABS:
        upper = lower + width
        if income > lower:
            tax += (min(income, upper) - lower) * rate
        lower = upper
    return tax


def in_hand_monthly_inr(ctc_lpa: float) -> float:
    """Estimated monthly take-home for a CTC in lakh per annum (new tax regime)."""
    ctc = ctc_lpa * LAKH
    basic = 0.5 * ctc
    emp_pf = 0.12 * basic
    gratuity = 0.0481 * basic
    gross = ctc - emp_pf - gratuity
    taxable = gross - 75_000
    if taxable <= INR_TAX_CUTOFF:
        tax = 0.0
    else:
        tax = min(_slab_tax(taxable), taxable - INR_TAX_CUTOFF)
    tax *= 1.04  # cess
    in_hand_year = gross - tax - 0.12 * basic - 2_400  # employee PF, professional tax
    return in_hand_year / 12


def passes_floor(
    r: PayRange | None, profile: Profile, fx: dict[str, float]
) -> Literal["pass", "fail", "unknown"]:
    """Fail only when the upper bound (or single value), annualised, is below the floor."""
    if r is None:
        return "unknown"
    _, hi, cur = to_annual(r, fx)
    if hi is None:
        return "unknown"
    floor = profile.floor_inr_lpa * LAKH if cur == "INR" else profile.floor_usd
    return "fail" if hi < floor else "pass"


def load_fx_fallback() -> dict[str, float]:
    with FX_FALLBACK_PATH.open(encoding="utf-8") as fh:
        return {k: float(v) for k, v in yaml.safe_load(fh).items()}


async def fetch_fx_live(client: httpx.AsyncClient) -> dict[str, float]:
    """Live USD-based rates; raises on any error."""
    resp = await client.get(FX_URL, timeout=10)
    resp.raise_for_status()
    return {k: float(v) for k, v in resp.json()["rates"].items()}


async def fetch_fx(client: httpx.AsyncClient) -> dict[str, float]:
    """Live USD-based rates; falls back to config/fx_fallback.yaml on any error.

    Daily caching belongs to the store, not here.
    """
    try:
        return await fetch_fx_live(client)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return load_fx_fallback()

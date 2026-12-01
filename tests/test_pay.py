import httpx
import pytest

from jobhunt.models import Profile, Skill
from jobhunt.pay import (
    PayRange,
    fetch_fx,
    in_hand_monthly_inr,
    parse_salary,
    passes_floor,
    to_annual,
)

FX = {"USD": 1.0, "INR": 88.0, "EUR": 0.92}


def _profile() -> Profile:
    return Profile(
        years=5,
        title_include=["engineer"],
        title_exclude=[],
        onsite_cities=[],
        floor_inr_lpa=16.0,
        floor_usd=18000,
        exclude_companies=[],
        skills=[Skill(name="python", level="strong")],
    )


def test_in_hand_16lpa():
    assert in_hand_monthly_inr(16.0) == pytest.approx(106_250, abs=500)
    assert in_hand_monthly_inr(16.0) >= 100_000


@pytest.mark.parametrize(
    "text, expected",
    [
        ("₹18-24 LPA", PayRange(1.8e6, 2.4e6, "INR", "year")),
        ("$4,000/month", PayRange(4000, 4000, "USD", "month")),
        ("€45k–55k", PayRange(45000, 55000, "EUR", "year")),
        ("₹1.5L per month", PayRange(150000, 150000, "INR", "month")),
        ("competitive", None),
        (None, None),
    ],
)
def test_parse_variants(text, expected):
    assert parse_salary(text) == expected


def test_to_annual_converts_hourly_and_foreign_currency():
    assert to_annual(PayRange(50, 60, "USD", "hour"), FX) == (104_000, 124_800, "USD")
    assert to_annual(PayRange(45000, 55000, "EUR", "year"), FX) == (
        pytest.approx(48_913.04),
        pytest.approx(59_782.61),
        "USD",
    )


def test_to_annual_unknown_currency_returns_none():
    assert to_annual(PayRange(1, 2, "GBP", "year"), FX) == (None, None, "GBP")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("₹10-14 LPA", "fail"),
        ("₹12-20 LPA", "pass"),
        (None, "unknown"),
        ("$15k-20k", "pass"),
        ("$10k-15k", "fail"),
    ],
)
def test_floor_upper_bound_rule(text, expected):
    assert passes_floor(parse_salary(text), _profile(), FX) == expected


class _FailingClient:
    async def get(self, *args, **kwargs):
        raise httpx.ConnectError("offline")


async def test_fetch_fx_falls_back_to_config_on_error():
    rates = await fetch_fx(_FailingClient())
    assert rates["USD"] == 1.0
    assert rates["INR"] > 0


async def test_fetch_fx_reads_rates_from_response():
    def handler(request):
        return httpx.Response(200, json={"rates": {"USD": 1.0, "INR": 90.0}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await fetch_fx(client) == {"USD": 1.0, "INR": 90.0}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("18-24 LPA", PayRange(1.8e6, 2.4e6, "INR", "year")),
        ("₹18-24 LPA (FY 2026-27)", PayRange(1.8e6, 2.4e6, "INR", "year")),
        ("₹18-24 LPA FY2026-27", PayRange(1.8e6, 2.4e6, "INR", "year")),
        ("₹15 to 20 LPA", PayRange(1.5e6, 2.0e6, "INR", "year")),
        ("$80k (₹70 LPA)", PayRange(80000, 80000, "USD", "year")),
        ("₹1-2 crore", PayRange(1e7, 2e7, "INR", "year")),
    ],
)
def test_parse_units_years_and_ranges(text, expected):
    assert parse_salary(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("$2000/month", PayRange(2000, 2000, "USD", "month")),
        ("₹2000 per month", PayRange(2000, 2000, "INR", "month")),
        ("$2025/month", PayRange(2025, 2025, "USD", "month")),
        ("₹18-24 LPA (FY 2026-27)", PayRange(1.8e6, 2.4e6, "INR", "year")),
        ("₹18-24 LPA FY26", PayRange(1.8e6, 2.4e6, "INR", "year")),
        ("₹18-24 LPA 2026/27", PayRange(1.8e6, 2.4e6, "INR", "year")),
    ],
)
def test_bare_salary_numbers_and_date_tokens(text, expected):
    assert parse_salary(text) == expected

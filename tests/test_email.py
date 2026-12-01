from datetime import UTC, datetime

from jobhunt.models import Eligibility, Job
from jobhunt.notify import email as mail
from jobhunt.pipeline import RankedJob, RunSummary
from jobhunt.score import FitResult, JDFacts
from jobhunt.sources.base import SourceResult


def _facts() -> JDFacts:
    return JDFacts(
        must_haves=[], nice_to_haves=[], years_min=None, remote_scope="worldwide",
        onsite_city=None, salary_text=None, seniority="mid",
    )


def _ranked(n: int, elig: Eligibility, title: str = "Backend Engineer", flags=()) -> RankedJob:
    job = Job(
        id=str(n), source="t", company=f"Co{n}", title=title,
        url=f"https://jobs.example.com/{n}", location="Remote", description="d",
        posted_at=datetime(2026, 11, 29, tzinfo=UTC),
    )
    return RankedJob(
        job=job, eligibility=elig, reasons=["pay_unknown"],
        fit=FitResult(score=70, matched=["Go"], missing=["Kafka"], flags=list(flags)),
        facts=_facts(), rank=70.0,
    )


def _summary(top, failed=()) -> RunSummary:
    return RunSummary(
        per_source={"remotive": SourceResult(count=3), "wwr": SourceResult(error="boom")},
        counts={"fetched": 3, "new": 2, "eligible": 1, "stretch": 1, "ineligible": 0,
                "extracted": 2, "deferred": 0},
        top=top, failed_stages=list(failed), models_used=["m/x"],
    )


def test_digest_renders():
    s = _summary([_ranked(1, Eligibility.ELIGIBLE), _ranked(2, Eligibility.STRETCH)])
    html = mail.render_digest(s)
    assert "https://jobs.example.com/1" in html and "https://jobs.example.com/2" in html
    assert "Kafka" in html and "pay unknown" in html
    assert "Stretch" in html
    assert "@" not in html.replace("@media", "")


def test_digest_hides_redaction_values_and_shows_flags_and_failures():
    secret = "+91 98765 43210"  # leak-scan: allow
    s = _summary(
        [_ranked(1, Eligibility.ELIGIBLE, title=f"Eng {secret}", flags=["no_explicit_requirements"])],
        failed=["notify"],
    )
    html = mail.render_digest(s, secrets=[secret, "me@example.com"])
    assert secret not in html and "me@example.com" not in html
    assert "no_explicit_requirements" in html
    assert "notify" in html and "red" in html


def test_send_digest_uses_gmail_ssl(monkeypatch):
    calls = {}

    class FakeSMTP:
        def __init__(self, host, port, **kw):
            calls["addr"] = (host, port)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def login(self, u, p):
            calls["login"] = (u, p)

        def send_message(self, msg):
            calls["msg"] = msg

    monkeypatch.setattr(mail.smtplib, "SMTP_SSL", FakeSMTP)
    mail.send_digest(_summary([_ranked(1, Eligibility.ELIGIBLE)]), "a@example.com", "pw", "to@example.com")
    assert calls["addr"] == ("smtp.gmail.com", 465)
    assert calls["login"] == ("a@example.com", "pw")
    assert calls["msg"]["To"] == "to@example.com"


def test_redaction_scrubs_fields_not_markup():
    s = _summary([_ranked(1, Eligibility.ELIGIBLE, title="Yes we hire +91 98765 43210")])  # leak-scan: allow
    s.top[0].job.url = "https://jobs.example.com/yes/1"
    html = mail.render_digest(s, secrets=["+91 98765 43210"])  # leak-scan: allow
    assert "98765" not in html
    assert "Yes we hire" in html
    assert 'href="https://jobs.example.com/yes/1"' in html and "<table>" in html


def test_subject_uses_post_recheck_counts_and_body_labels_prescreen():
    s = _summary([_ranked(1, Eligibility.ELIGIBLE)])
    s.ranked_eligible, s.ranked_stretch = 1, 0
    s.counts["eligible"], s.counts["stretch"] = 9, 8
    assert "pre-screen" in mail.render_digest(s)
    calls = {}

    class FakeSMTP:
        def __init__(self, *a, **k): ...
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def login(self, u, p): ...
        def send_message(self, msg): calls["msg"] = msg

    import pytest
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mail.smtplib, "SMTP_SSL", FakeSMTP)
        mail.send_digest(s, "a@example.com", "pw", "to@example.com")
    assert "1 eligible" in calls["msg"]["Subject"] and "9" not in calls["msg"]["Subject"]

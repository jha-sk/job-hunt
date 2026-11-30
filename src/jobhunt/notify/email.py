import smtplib
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from jobhunt.models import Eligibility

_ENV = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    autoescape=select_autoescape(["html", "j2"]),
)


def status_line(summary) -> str:
    ok = [n for n, r in summary.per_source.items() if not r.error]
    bad = [n for n, r in summary.per_source.items() if r.error]
    c = summary.counts
    parts = [
        f"sources OK {len(ok)}, failed {len(bad)}" + (f" ({', '.join(bad)})" if bad else ""),
        "models used: " + (", ".join(summary.models_used) or "none"),
        f"fetched {c['fetched']}, new {c['new']}, extracted {c['extracted']}",
    ]
    if c["deferred"]:
        parts.append(f"{c['deferred']} deferred, waiting for quota")
    if summary.no_models:
        parts.append("no admitted models — run `jobhunt eval --tier B`")
    return " | ".join(parts)


def render_digest(summary, secrets: list[str] | tuple[str, ...] = ()) -> str:
    rows = summary.top
    html = _ENV.get_template("digest.html.j2").render(
        date=datetime.now(UTC).date().isoformat(),
        failed_stages=summary.failed_stages,
        status_line=status_line(summary),
        eligible=[r for r in rows if r.eligibility == Eligibility.ELIGIBLE],
        stretch=[r for r in rows if r.eligibility == Eligibility.STRETCH],
    )
    for s in sorted({s.strip() for s in secrets if s and s.strip()}, key=len, reverse=True):
        html = _replace_ci(html, s)
    return html


def _replace_ci(text: str, needle: str) -> str:
    import re

    return re.sub(re.escape(needle), "[REDACTED]", text, flags=re.IGNORECASE)


def send_digest(
    summary,
    smtp_user: str,
    smtp_app_password: str,
    to_addr: str,
    html: str | None = None,
    secrets: list[str] | tuple[str, ...] = (),
) -> None:
    html = html if html is not None else render_digest(summary, secrets)
    c = summary.counts
    msg = EmailMessage()
    msg["Subject"] = f"Job digest: {c['eligible']} eligible, {c['stretch']} stretch"
    msg["From"] = smtp_user
    msg["To"] = to_addr
    msg.set_content(status_line(summary) + "\n\nOpen in an HTML-capable client.")
    msg.add_alternative(html, subtype="html")
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(smtp_user, smtp_app_password)
        smtp.send_message(msg)

import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# +CC and grouped digits, e.g. "+91 98765 43210", "+1 (415) 555-2671"  # leak-scan: allow
_INTL_PHONE = re.compile(r"\+\d[\d\s().-]{7,}\d")
# bare 10-digit, or 5+5 grouped (Indian mobile)
_LOCAL_PHONE = re.compile(r"(?<!\d)\d{5}[ -]?\d{5}(?!\d)")

MASK = "[REDACTED]"


def redact(text: str, secrets: list[str]) -> str:
    for s in sorted({s.strip() for s in secrets if s and s.strip()}, key=len, reverse=True):
        text = re.sub(re.escape(s), MASK, text, flags=re.IGNORECASE)
    for pat in (_EMAIL, _INTL_PHONE, _LOCAL_PHONE):
        text = pat.sub(MASK, text)
    return text

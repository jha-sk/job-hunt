from jobhunt.llm.redact import redact


def test_redact():
    text = "Asha Verma (asha.v@example.com) +91 98765 43210 or 9876543210 likes Python"  # leak-scan: allow
    out = redact(text, ["asha verma"])
    assert "Asha" not in out and "@" not in out
    assert "98765" not in out and "9876543210" not in out  # leak-scan: allow
    assert out.count("[REDACTED]") == 4
    assert "likes Python" in out


def test_redact_ordinary_text_untouched():
    assert redact("Senior Python engineer, 5 years, 2024", ["zzz"]) == "Senior Python engineer, 5 years, 2024"


def test_redact_international_phone():
    assert "[REDACTED]" in redact("call +1 (415) 555-2671 now", [])

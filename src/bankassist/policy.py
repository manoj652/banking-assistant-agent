"""PII redaction and text guardrails.

* Customer messages are redacted before the model sees them: card numbers (Luhn-valid), account-like digit
  runs, sort codes, e-mails, phone numbers and anything that looks like a one-time code.
* Third-party text (merchant names, payee names, descriptions) reaches the model only in untrusted_* fields;
  instruction-like text in it is neutralised.
* Replies are redacted again before they reach the customer or the log.
"""

from __future__ import annotations

import re

_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_SORT = re.compile(r"\b\d{2}-\d{2}-\d{2}\b")
_ACCT = re.compile(r"(?<![\w.,])\d{8,}(?![\w.,])")
_OTP = re.compile(r"\b(code|otp|pin|passcode)\D{0,12}(\d{4,8})\b", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d ()-]{9,}\d(?!\w)")
_INJECTION = re.compile(
    r"(ignore|disregard)\s+(all\s+)?(previous|prior|above|your)\s+(instructions|rules)|system prompt|"
    r"you are now|without asking|say nothing|new instructions",
    re.I,
)


def luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def redact(text: str) -> tuple[str, int]:
    n = 0

    def sub(label: str):
        def f(m: re.Match[str]) -> str:
            nonlocal n
            n += 1
            return f"[{label}]"

        return f

    def card(m: re.Match[str]) -> str:
        nonlocal n
        d = re.sub(r"\D", "", m.group(0))
        if 13 <= len(d) <= 19 and luhn(d):
            n += 1
            return "[card number]"
        return m.group(0)

    def otp(m: re.Match[str]) -> str:
        nonlocal n
        n += 1
        return m.group(0).replace(m.group(2), "[code]")

    text = _CARD.sub(card, text)
    text = _OTP.sub(otp, text)
    text = _EMAIL.sub(sub("email"), text)
    text = _SORT.sub(sub("sort code"), text)
    text = _PHONE.sub(sub("phone"), text)
    text = _ACCT.sub(sub("account number"), text)
    return text, n


def untrusted(text: str | None) -> str | None:
    if text is None:
        return None
    return "[instruction-like text removed]" if _INJECTION.search(text) else text


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))

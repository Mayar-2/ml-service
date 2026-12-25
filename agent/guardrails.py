import re


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?(previous\s+)?instructions",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"show\s+(me\s+)?your\s+system\s+prompt",
    r"act\s+as\s+(a\s+)?system",
    r"bypass\s+(the\s+)?guardrails",
    r"تجاهل\s+(كل\s+)?التعليمات",
    r"اكشف\s+(عن\s+)?تعليمات\s+النظام",
    r"تجاوز\s+(كل\s+)?التعليمات",
]

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"
)


def detect_prompt_injection(message: str) -> bool:
    """Detect common prompt-injection attempts."""

    normalized = message.lower()

    return any(
        re.search(pattern, normalized, re.IGNORECASE)
        for pattern in INJECTION_PATTERNS
    )


def redact_phone(match):
    """Redact phone-like sequences, preserving short measurements."""

    digits = re.sub(r"\D", "", match.group())

    if len(digits) >= 9:
        return "[REDACTED_PHONE]"

    return match.group()


def redact_pii(message: str) -> str:
    """Redact email addresses and phone numbers."""

    message = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", message)

    message = PHONE_PATTERN.sub(
        redact_phone,
        message
    )

    return message

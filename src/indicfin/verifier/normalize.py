"""Text normalisation shared by the calc sandbox, verifier and numeric gate."""

import re
import unicodedata
from decimal import Decimal, InvalidOperation

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
INSUFFICIENT = "INSUFFICIENT"

# Compared after NFD + nukta removal, so "हज़ार"/"हजार" and "करोड़"/"करोड" both match.
_SCALES = {
    "lakh": 10**5,
    "lac": 10**5,
    "लाख": 10**5,
    "crore": 10**7,
    "cr": 10**7,
    "करोड": 10**7,
    "thousand": 10**3,
    "हजार": 10**3,
}
_CURRENCY = re.compile(r"₹|\bINR\b|\bRs\.?|रुपये|रुपए|रुपया|रु\.?|\brupees?\b", re.IGNORECASE)
_LATEX = re.compile(r"\\(?:text|mathrm|textbf)\s*\{([^{}]*)\}")
_NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([^\d\s.,]*)")


def ascii_digits(s: str) -> str:
    return s.translate(DEVANAGARI_DIGITS)


def _plain(s: str) -> str:
    s = unicodedata.normalize("NFD", ascii_digits(s)).replace("\u093c", "")  # drop nukta
    s = _LATEX.sub(r"\1", s)
    for junk in ("\\$", "$", "\\,", "\\;", "\\!", "\\ ", "≈", "~"):
        s = s.replace(junk, " ")
    s = _CURRENCY.sub(" ", s)
    s = re.sub(r"/-\s*$", "", s.strip())
    return s.strip()


def parse_answer(box: str) -> Decimal | str | None:
    """Boxed text -> Decimal, INSUFFICIENT, or None if it isn't exactly one amount."""
    s = _plain(box)
    if s.upper() == INSUFFICIENT:
        return INSUFFICIENT
    m = _NUMBER.fullmatch(s)
    if not m:
        return None
    num, word = m.group(1).replace(",", ""), m.group(2).lower()
    if word and word not in _SCALES:
        return None
    try:
        return Decimal(num) * _SCALES.get(word, 1)
    except InvalidOperation:
        return None

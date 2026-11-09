"""Number/currency formatting for questions and solutions (Indian grouping, lakh/crore, currency markers)."""

import random
from decimal import Decimal

from indicfin.families.base import f

CURRENCY = {"en": ("₹", "Rs. ", "INR ", "₹"), "hinglish": ("₹", "Rs. ", "Rs ", "₹"), "hi": ("₹", "रु. ", "₹", "₹")}
TO_DEVANAGARI = str.maketrans("0123456789", "०१२३४५६७८९")


def indian(d: Decimal) -> str:
    """2500 -> '2,500'; 1234567.5 -> '12,34,567.50'; drops '.00'."""
    s = format(abs(d).quantize(Decimal("0.01")), "f")
    whole, frac = s.split(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    out = ",".join(([head] if head else []) + groups + [tail])
    return ("-" if d < 0 else "") + out + ("" if frac == "00" else "." + frac)


def money(d: Decimal, lang: str, rng: random.Random) -> str:
    """Question-side amount in a randomly varied but natural style."""
    cur = rng.choice(CURRENCY[lang])
    if d >= 100000 and d % 100000 == 0 and rng.random() < 0.4:  # lakh / crore wording
        if d % 10000000 == 0:
            num, word = f(d / 10000000), {"hi": "करोड़", "en": "crore", "hinglish": "crore"}[lang]
        else:
            num, word = f(d / 100000), {"hi": "लाख", "en": "lakh", "hinglish": "lakh"}[lang]
        body = f"{num} {word}"
    else:
        body = indian(d) if rng.random() < 0.8 else f(d)
    if lang == "hi" and rng.random() < 0.1:
        body = body.translate(TO_DEVANAGARI)
    return f"{cur}{body}"


def pct(d: Decimal, lang: str = "en", rng: random.Random | None = None) -> str:
    s = f(d)
    if lang == "hi" and rng is not None and rng.random() < 0.1:
        s = s.translate(TO_DEVANAGARI)
    return f"{s}%"


def value(d: Decimal) -> str:
    """Solution-side step value: money-like values grouped, small factors/rates plain."""
    return indian(d) if abs(d) >= 1000 else f(d)

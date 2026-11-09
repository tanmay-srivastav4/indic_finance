"""Shared types/helpers for task families.

Convention: percentages are stored as the number shown in the question (18 for 18%), so the
numeric gate and the calc anti-gaming rule can match params against question text directly.
Step `expr` is a plain ASCII arithmetic expression whose numbers are question numbers or
values of earlier steps (as rendered), so a model can reproduce it and the sandbox can re-run it.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

Params = dict[str, Decimal]


@dataclass(frozen=True)
class Step:
    kind: str  # e.g. "gst_amount"; renderers map kind -> per-language sentence
    expr: str
    value: Decimal


@dataclass(frozen=True)
class Family:
    id: str
    tier: int
    required_params: tuple[str, ...]
    tol_abs: Decimal
    tol_rel: Decimal
    sample: Callable[[random.Random], Params]
    solve: Callable[[Params], Decimal]
    steps: Callable[[Params], list[Step]]
    reference_calc: Callable[[Params], str]
    held_out: bool = False


TOL_T1 = (Decimal("0.5"), Decimal("0.0005"))
TOL_T2 = (Decimal(1), Decimal("0.001"))


def q(d: Decimal, places: int = 2) -> Decimal:
    return d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def f(d: Decimal) -> str:
    """Decimal -> shortest plain string ('2500', '0.0075', '1.18'), never scientific notation."""
    s = format(d, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def rint(rng: random.Random, lo: int, hi: int, step: int = 1) -> Decimal:
    return Decimal(rng.randrange(lo, hi + 1, step))


def rhalf(rng: random.Random, lo: int, hi: int) -> Decimal:
    """Rate in [lo, hi] with 0.5 granularity, mostly whole numbers (as real offers are)."""
    whole = rint(rng, lo, hi)
    return whole + Decimal("0.5") if whole < hi and rng.random() < 0.3 else whole


# ---- shared EMI chain (used by emi and loan_total_interest) ----
def emi_exact(P: Decimal, r: Decimal, n: Decimal) -> Decimal:
    i = r / 1200
    g = (1 + i) ** int(n)
    return P * i * g / (g - 1)


def emi_steps(P: Decimal, r: Decimal, n: Decimal) -> list[Step]:
    i = q(r / 1200, 8)
    g = q((1 + i) ** int(n), 6)
    return [
        Step("monthly_rate", f"{f(r)}/12/100", i),
        Step("growth_factor", f"(1+{f(i)})**{f(n)}", g),
        Step("emi", f"{f(P)}*{f(i)}*{f(g)}/({f(g)}-1)", q(emi_exact(P, r, n))),
    ]


def emi_reference(P: Decimal, r: Decimal, n: Decimal) -> str:
    i = f"({f(r)}/1200)"
    return f"{f(P)}*{i}*(1+{i})**{f(n)}/((1+{i})**{f(n)}-1)"

from decimal import Decimal

from .base import TOL_T2, Family, Step, f, q, rint

RATES = (5, 12, 18, 28)


def sample(rng):
    return {"total": rint(rng, 100, 200000), "rate": Decimal(rng.choice(RATES))}


def solve(p):
    return q(p["total"] / (1 + p["rate"] / 100))


def steps(p):
    div = 1 + p["rate"] / 100
    return [
        Step("divisor", f"1+{f(p['rate'])}/100", div),
        Step("base_price", f"{f(p['total'])}/{f(div)}", solve(p)),
    ]


def reference_calc(p):
    return f"{f(p['total'])}/(1+{f(p['rate'])}/100)"


FAMILY = Family("gst_inc_base", 2, ("total", "rate"), *TOL_T2, sample, solve, steps, reference_calc)

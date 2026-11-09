from decimal import Decimal

from .base import TOL_T1, Family, Step, f, q, rint

RATES = (5, 12, 18, 28)


def sample(rng):
    return {"price": rint(rng, 100, 200000), "rate": Decimal(rng.choice(RATES))}


def solve(p):
    return q(p["price"] * (1 + p["rate"] / 100))


def steps(p):
    gst = q(p["price"] * p["rate"] / 100)
    return [
        Step("gst_amount", f"{f(p['price'])}*{f(p['rate'])}/100", gst),
        Step("total", f"{f(p['price'])}+{f(gst)}", solve(p)),
    ]


def reference_calc(p):
    return f"{f(p['price'])}*(1+{f(p['rate'])}/100)"


FAMILY = Family("gst_add", 1, ("price", "rate"), *TOL_T1, sample, solve, steps, reference_calc)

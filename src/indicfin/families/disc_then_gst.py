"""HELD OUT: only ever appears in test_heldout."""

from decimal import Decimal

from .base import TOL_T2, Family, Step, f, q, rint

RATES = (5, 12, 18, 28)


def sample(rng):
    return {"mrp": rint(rng, 200, 100000), "d": rint(rng, 5, 60), "rate": Decimal(rng.choice(RATES))}


def solve(p):
    return q(p["mrp"] * (1 - p["d"] / 100) * (1 + p["rate"] / 100))


def steps(p):
    disc = q(p["mrp"] * (100 - p["d"]) / 100)
    gst = q(disc * p["rate"] / 100)
    return [
        Step("discounted_price", f"{f(p['mrp'])}*(100-{f(p['d'])})/100", disc),
        Step("gst_amount", f"{f(disc)}*{f(p['rate'])}/100", gst),
        Step("total", f"{f(disc)}+{f(gst)}", solve(p)),
    ]


def reference_calc(p):
    return f"{f(p['mrp'])}*(1-{f(p['d'])}/100)*(1+{f(p['rate'])}/100)"


FAMILY = Family("disc_then_gst", 3, ("mrp", "d", "rate"), *TOL_T2, sample, solve, steps, reference_calc, held_out=True)

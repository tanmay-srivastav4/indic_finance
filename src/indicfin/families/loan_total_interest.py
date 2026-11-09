"""HELD OUT: only ever appears in test_heldout. Uses the rounded EMI, as banks do."""

from decimal import Decimal

from .base import Family, Step, emi_exact, emi_reference, emi_steps, f, q, rhalf, rint


def sample(rng):
    return {"P": rint(rng, 50000, 5000000, 1000), "r": rhalf(rng, 6, 18), "n": rint(rng, 6, 360, 6)}


def _emi(p):
    return q(emi_exact(p["P"], p["r"], p["n"]))


def solve(p):
    return q(_emi(p) * p["n"] - p["P"])


def steps(p):
    paid = q(_emi(p) * p["n"])
    return emi_steps(p["P"], p["r"], p["n"]) + [
        Step("total_paid", f"{f(_emi(p))}*{f(p['n'])}", paid),
        Step("total_interest", f"{f(paid)}-{f(p['P'])}", solve(p)),
    ]


def reference_calc(p):
    return f"{emi_reference(p['P'], p['r'], p['n'])}*{f(p['n'])}-{f(p['P'])}"


FAMILY = Family(
    "loan_total_interest",
    3,
    ("P", "r", "n"),
    Decimal(5),
    Decimal("0.002"),
    sample,
    solve,
    steps,
    reference_calc,
    held_out=True,
)

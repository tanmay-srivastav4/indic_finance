from decimal import Decimal

from .base import TOL_T2, Family, Step, f, q, rhalf, rint


def sample(rng):
    return {
        "P": rint(rng, 5000, 1000000, 100),
        "r": rhalf(rng, 4, 15),
        "n": rint(rng, 1, 10),
        "k": Decimal(rng.choice((1, 2, 4))),
    }


def _growth(p):
    return (1 + p["r"] / p["k"] / 100) ** int(p["k"] * p["n"])


def solve(p):
    return q(p["P"] * _growth(p) - p["P"])


def _rate_expr(p):  # annual compounding reads naturally without "/1"
    return f"{f(p['r'])}/100" if p["k"] == 1 else f"{f(p['r'])}/{f(p['k'])}/100"


def steps(p):
    periods = p["k"] * p["n"]
    g = q(_growth(p), 6)
    amount = q(p["P"] * _growth(p))
    head = [] if p["k"] == 1 else [Step("periods", f"{f(p['k'])}*{f(p['n'])}", periods)]
    return head + [
        Step("growth_factor", f"(1+{_rate_expr(p)})**{f(periods)}", g),
        Step("amount", f"{f(p['P'])}*{f(g)}", amount),
        Step("ci_interest", f"{f(amount)}-{f(p['P'])}", solve(p)),
    ]


def reference_calc(p):
    exp = f(p["n"]) if p["k"] == 1 else f"({f(p['k'])}*{f(p['n'])})"
    return f"{f(p['P'])}*(1+{_rate_expr(p)})**{exp}-{f(p['P'])}"


FAMILY = Family("ci", 2, ("P", "r", "n", "k"), *TOL_T2, sample, solve, steps, reference_calc)

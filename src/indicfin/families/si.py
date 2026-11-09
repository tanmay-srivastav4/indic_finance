from .base import TOL_T1, Family, Step, f, q, rhalf, rint


def sample(rng):
    return {"P": rint(rng, 5000, 1000000, 100), "r": rhalf(rng, 4, 15), "t": rint(rng, 1, 10)}


def solve(p):
    return q(p["P"] * p["r"] * p["t"] / 100)


def steps(p):
    yearly = q(p["P"] * p["r"] / 100)
    return [
        Step("yearly_interest", f"{f(p['P'])}*{f(p['r'])}/100", yearly),
        Step("total_interest", f"{f(yearly)}*{f(p['t'])}", solve(p)),
    ]


def reference_calc(p):
    return f"{f(p['P'])}*{f(p['r'])}*{f(p['t'])}/100"


FAMILY = Family("si", 1, ("P", "r", "t"), *TOL_T1, sample, solve, steps, reference_calc)

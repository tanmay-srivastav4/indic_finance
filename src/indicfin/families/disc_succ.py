from .base import TOL_T1, Family, Step, f, q, rint


def sample(rng):
    return {"mrp": rint(rng, 200, 100000), "d1": rint(rng, 5, 50), "d2": rint(rng, 5, 40)}


def solve(p):
    return q(p["mrp"] * (1 - p["d1"] / 100) * (1 - p["d2"] / 100))


def steps(p):
    first = q(p["mrp"] * (100 - p["d1"]) / 100)
    return [
        Step("after_first_discount", f"{f(p['mrp'])}*(100-{f(p['d1'])})/100", first),
        Step("after_second_discount", f"{f(first)}*(100-{f(p['d2'])})/100", solve(p)),
    ]


def reference_calc(p):
    return f"{f(p['mrp'])}*(1-{f(p['d1'])}/100)*(1-{f(p['d2'])}/100)"


# Tier 2 by difficulty; tolerance is T1-sized per the spec table (amounts stay exact to the paisa).
FAMILY = Family("disc_succ", 2, ("mrp", "d1", "d2"), *TOL_T1, sample, solve, steps, reference_calc)

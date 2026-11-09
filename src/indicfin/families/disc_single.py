from .base import TOL_T1, Family, Step, f, q, rint


def sample(rng):
    return {"mrp": rint(rng, 200, 100000), "d": rint(rng, 5, 60)}


def solve(p):
    return q(p["mrp"] * (1 - p["d"] / 100))


def steps(p):
    disc = q(p["mrp"] * p["d"] / 100)
    return [
        Step("discount_amount", f"{f(p['mrp'])}*{f(p['d'])}/100", disc),
        Step("final_price", f"{f(p['mrp'])}-{f(disc)}", solve(p)),
    ]


def reference_calc(p):
    return f"{f(p['mrp'])}*(1-{f(p['d'])}/100)"


FAMILY = Family("disc_single", 1, ("mrp", "d"), *TOL_T1, sample, solve, steps, reference_calc)

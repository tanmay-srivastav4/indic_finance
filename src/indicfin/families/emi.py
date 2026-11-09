from .base import TOL_T2, Family, emi_exact, emi_reference, emi_steps, q, rhalf, rint


def sample(rng):
    return {"P": rint(rng, 50000, 5000000, 1000), "r": rhalf(rng, 6, 18), "n": rint(rng, 6, 360, 6)}


def solve(p):
    return q(emi_exact(p["P"], p["r"], p["n"]))


def steps(p):
    return emi_steps(p["P"], p["r"], p["n"])


def reference_calc(p):
    return emi_reference(p["P"], p["r"], p["n"])


FAMILY = Family("emi", 3, ("P", "r", "n"), *TOL_T2, sample, solve, steps, reference_calc)

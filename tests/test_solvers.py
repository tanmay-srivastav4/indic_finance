import random
from decimal import Decimal

import pytest

from indicfin.calc.sandbox import evaluate as ev
from indicfin.families import FAMILIES, HELD_OUT, TRAIN


def within(pred: Decimal, gold: Decimal, fam) -> bool:
    return abs(pred - gold) <= max(fam.tol_abs, fam.tol_rel * abs(gold))


def test_registry():
    assert len(FAMILIES) == 9
    assert set(HELD_OUT) == {"disc_then_gst", "loan_total_interest"}
    assert len(TRAIN) == 7
    assert {f.tier for f in FAMILIES.values()} == {1, 2, 3}


KNOWN = [
    ("gst_add", {"price": "2500", "rate": "18"}, "2950.00"),
    ("disc_single", {"mrp": "2000", "d": "10"}, "1800.00"),
    ("si", {"P": "10000", "r": "10", "t": "2"}, "2000.00"),
    ("gst_inc_base", {"total": "1180", "rate": "18"}, "1000.00"),
    ("disc_succ", {"mrp": "1000", "d1": "20", "d2": "10"}, "720.00"),
    ("ci", {"P": "10000", "r": "10", "n": "2", "k": "1"}, "2100.00"),
    ("ci", {"P": "10000", "r": "8", "n": "1", "k": "4"}, "824.32"),
    ("emi", {"P": "500000", "r": "9", "n": "60"}, "10379.18"),
    ("disc_then_gst", {"mrp": "2500", "d": "10", "rate": "18"}, "2655.00"),
    ("loan_total_interest", {"P": "500000", "r": "9", "n": "60"}, "122750.80"),
]


@pytest.mark.parametrize("fid,params,expected", KNOWN)
def test_known_values(fid, params, expected):
    fam = FAMILIES[fid]
    p = {k: Decimal(v) for k, v in params.items()}
    assert fam.solve(p) == Decimal(expected)
    assert fam.steps(p)[-1].value == Decimal(expected)


@pytest.mark.parametrize("fid", sorted(FAMILIES))
def test_family_invariants(fid):
    fam = FAMILIES[fid]
    for seed in range(300):
        p = fam.sample(random.Random(seed))
        assert p == fam.sample(random.Random(seed))  # deterministic
        assert set(fam.required_params) <= set(p)
        assert all(isinstance(v, Decimal) for v in p.values())
        target = fam.solve(p)
        assert target > 0 and target == target.quantize(Decimal("0.01"))
        steps = fam.steps(p)
        assert steps[-1].value == target
        assert len({s.kind for s in steps}) == len(steps)
        for s in steps:  # every step expression reproduces its value (within family tolerance)
            assert within(ev(s.expr), s.value, fam), (p, s)
        assert within(ev(fam.reference_calc(p)), target, fam), p

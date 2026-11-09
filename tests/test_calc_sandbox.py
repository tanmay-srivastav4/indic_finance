import random
from decimal import Decimal as D

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from indicfin.calc.sandbox import calc_ok, evaluate, extract_calc, run_calc
from indicfin.families import FAMILIES


def test_extract_last_calc_line():
    t = "1. GST = 450\ncalc: 1+1\nmore\n  calc:  2500*1.18  \n\\boxed{2950}"
    assert extract_calc(t) == "2500*1.18"
    assert extract_calc("no calc here \\boxed{1}") is None
    assert extract_calc("calc: " + "1+" * 150 + "1") is None  # > 200 chars


@pytest.mark.parametrize(
    "expr,val",
    [
        ("2500*1.18", "2950"),
        ("2500 × 1.18", "2950"),
        ("3000 ÷ 4", "750"),
        ("1.02^4", "1.08243216"),
        ("1,00,000*9/100", "9000"),
        ("२५००*१.१८", "2950"),
        ("-(5-10)", "5"),
        ("2500*1.18 = 2950", "2950"),  # trailing "= result" is ignored
        ("`2500*1.18`", "2950"),
        ("₹2500*1.18", "2950"),
        ("10 − 4", "6"),  # unicode minus
    ],
)
def test_evaluate_ok(expr, val):
    assert evaluate(expr) == D(val)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo hi')",
        "().__class__.__bases__",
        "x+1",
        "abs(-3)",
        "lambda: 1",
        "[1,2][0]",
        "'ab'*3",
        "True+1",
        "1j*2",
        "...",
        "9**9**9",
        "10**500",
        "2000000**2",
        "1/0",
        "10**14*1000",  # result above 1e15 cap
        "(-8)**0.5",
        "1 if 1 else 2",
        "1<2",
        "1//2",
        "7%3",
        "",
        "(" * 300 + "1" + ")" * 300,
    ],
)
def test_evaluate_rejects(expr):
    assert evaluate(expr) is None


@settings(max_examples=500, deadline=None)
@given(st.text(max_size=250))
def test_fuzz_never_raises(s):
    v = evaluate(s)
    assert v is None or isinstance(v, D)
    run_calc("calc: " + s)


@settings(max_examples=300, deadline=None)
@given(st.text(alphabet="0123456789+-*/().^ ×÷e_", max_size=80))
def test_fuzz_arith_alphabet(s):
    v = evaluate(s)
    assert v is None or abs(v) <= D("1e15")


TOL = (D(1), D("0.001"))


@pytest.mark.parametrize(
    "line,qnums,boxed,ok",
    [
        ("calc: 2500*1.18", ["2500", "18"], "2950", True),  # 1.18 derived from 18%
        ("calc: 2500*(1+18/100)", ["2500", "18"], "2950", True),
        ("calc: 2500*0.90*1.18", ["2500", "10", "18"], "2655", True),  # 0.90 = 1-10%
        ("calc: 500000*(9/1200)*(1+9/1200)**60/((1+9/1200)**60-1)", ["500000", "9", "60"], "10379.18", True),
        ("calc: 500000*0.0075*1.565681/(1.565681-1)", ["500000", "9", "60"], "10379.18", True),  # 0.0075 = 9/1200
        ("calc: 2950", ["2500", "18"], "2950", False),  # no operator
        ("calc: 2950*1", ["2500", "18"], "2950", False),  # no question numbers
        ("calc: 2500+450", ["2500", "18"], "2950", False),  # only one question number
        ("calc: 2500*1.18", ["2500", "18"], "3000", False),  # doesn't match the box
        ("no calc line", ["2500", "18"], "2950", False),
        ("calc: __import__('os')", ["2500", "18"], "2950", False),
    ],
)
def test_calc_ok_rule(line, qnums, boxed, ok):
    assert calc_ok(line, [D(x) for x in qnums], D(boxed), *TOL) is ok


@pytest.mark.parametrize("fid", sorted(FAMILIES))
def test_family_reference_calcs_are_calc_ok(fid):
    fam = FAMILIES[fid]
    for seed in range(100):
        p = fam.sample(random.Random(seed))
        target = fam.solve(p)
        assert calc_ok("calc: " + fam.reference_calc(p), list(p.values()), target, fam.tol_abs, fam.tol_rel), p

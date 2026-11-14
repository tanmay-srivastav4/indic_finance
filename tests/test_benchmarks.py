from indicfin.evaluation.benchmarks import correct

B = chr(92) + "boxed"
FRAC = chr(92) + "frac{1}{2}"


def test_numeric_scoring():
    n = {"kind": "number", "gold": "18"}
    assert correct(n, f"so {B}{{18}} dollars") and correct(n, "The answer is 18.") and correct(n, f"{B}{{$18}}")
    assert not correct(n, f"{B}{{17}}") and not correct(n, "no number")
    assert correct({"kind": "number", "gold": "2.5"}, f"{B}{{2.50}}")


def test_symbolic_scoring():
    m = {"kind": "math", "gold": FRAC}
    assert correct(m, f"{B}{{0.5}}") and correct(m, f"{B}{{{FRAC}}}") and not correct(m, f"{B}{{1/3}}")
    assert correct({"kind": "math", "gold": "x^2+2x+1"}, f"{B}{{(x+1)^2}}")

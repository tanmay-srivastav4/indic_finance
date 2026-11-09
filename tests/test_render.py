import random
import re
from decimal import Decimal as D

import pytest

from indicfin.calc.sandbox import calc_ok
from indicfin.families import FAMILIES
from indicfin.render import LANGS, render_question, render_solution, unanswerable_params
from indicfin.render.numbers import indian


@pytest.mark.parametrize(
    "x,s",
    [
        ("2500", "2,500"),
        ("100000", "1,00,000"),
        ("12345678.5", "1,23,45,678.50"),
        ("999", "999"),
        ("10379.18", "10,379.18"),
    ],
)
def test_indian_grouping(x, s):
    assert indian(D(x)) == s


@pytest.mark.parametrize("lang", sorted(LANGS))
@pytest.mark.parametrize("fid", sorted(FAMILIES))
def test_questions_and_solutions(lang, fid):
    fam = FAMILIES[fid]
    assert len(LANGS[lang].QUESTIONS[fid]) >= 4
    for seed in range(60):
        rng = random.Random(seed)
        p = fam.sample(rng)
        _tid, q = render_question(fid, p, lang, rng)
        assert "{" not in q and "}" not in q, q
        sol = render_solution(fid, p, lang)
        assert sol.count("\\boxed{") == 1 and sol.endswith("}")
        assert re.search(r"^calc: ", sol, re.MULTILINE)
        assert calc_ok(sol, list(p.values()), fam.solve(p), fam.tol_abs, fam.tol_rel), sol
        assert len(re.findall(r"^\d+\. ", sol, re.MULTILINE)) == len(fam.steps(p))


@pytest.mark.parametrize("lang", sorted(LANGS))
def test_unanswerable(lang):
    seen = 0
    for fid in FAMILIES:
        for missing in unanswerable_params(fid, lang):
            fam = FAMILIES[fid]
            assert missing in fam.required_params
            for seed in range(20):
                rng = random.Random(seed)
                p = fam.sample(rng)
                tid, q = render_question(fid, p, lang, rng, missing=missing)
                assert "{" not in q and ".u_" in tid
                sol = render_solution(fid, p, lang, missing=missing)
                assert sol.endswith("\\boxed{INSUFFICIENT}") and "calc:" not in sol
                seen += 1
    assert seen > 0
    # spec examples must be covered: EMI w/o tenure, GST w/o rate, SI w/o time
    assert "n" in unanswerable_params("emi", lang)
    assert "rate" in unanswerable_params("gst_add", lang)
    assert "t" in unanswerable_params("si", lang)

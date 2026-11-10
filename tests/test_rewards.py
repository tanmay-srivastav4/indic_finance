import random

import pytest

from indicfin.families import FAMILIES, TRAIN
from indicfin.render import render_solution
from indicfin.rewards import (
    calc_reward,
    columns,
    correctness_reward,
    format_reward,
    language_reward,
    process_reward,
    script_share,
)


def rec_for(fid="disc_succ", lang="en", seed=0, missing=None):
    """Minimal record like build._record produces (only fields rewards need)."""
    fam = FAMILIES[fid]
    p = fam.sample(random.Random(seed))
    shown = {k: v for k, v in p.items() if k != missing}
    return {
        "answerable": missing is None,
        "language": lang,
        "question_numbers": [str(v) for k, v in shown.items() if k != "k"],
        "target": {
            "value": str(fam.solve(p)) if not missing else "INSUFFICIENT",
            "tol_abs": str(fam.tol_abs),
            "tol_rel": str(fam.tol_rel),
        },
        "steps": [] if missing else [{"kind": s.kind, "expr": s.expr, "value": str(s.value)} for s in fam.steps(p)],
        "solution": render_solution(fid, p, lang, missing=missing),
    }


def call(fn, rec, completions, n_given=0):
    cols = columns(rec, n_given=n_given)
    kw = {k: [v] * len(completions) for k, v in cols.items()}
    return fn(prompts=["p"] * len(completions), completions=completions, **kw)


ALL = [correctness_reward, format_reward, calc_reward, process_reward, language_reward]


@pytest.mark.parametrize("lang", ["en", "hi", "hinglish"])
@pytest.mark.parametrize("fid", TRAIN)
def test_gold_solutions_get_full_reward(fid, lang):
    rec = rec_for(fid, lang, seed=3)
    for fn in ALL:
        r = call(fn, rec, [rec["solution"]])[0]
        # process reward is 0 when there are no intermediate values (single remaining step)
        expected = 1.0 if (fn is not process_reward or len(rec["steps"]) > 1) else 0.0
        assert r == expected, (fn.__name__, fid, lang, rec["solution"])


def test_both_completion_shapes():
    rec = rec_for()
    s = rec["solution"]
    assert call(correctness_reward, rec, [s]) == call(correctness_reward, rec, [[{"role": "assistant", "content": s}]])


def test_wrong_and_multibox():
    rec = rec_for()
    wrong = rec["solution"].rsplit("\\boxed", 1)[0] + "\\boxed{1}"
    assert call(correctness_reward, rec, [wrong]) == [0.0]
    assert call(format_reward, rec, [wrong]) == [1.0]
    two = rec["solution"] + " \\boxed{1}"
    assert call(correctness_reward, rec, [two]) == [0.0] and call(format_reward, rec, [two]) == [0.0]
    assert call(process_reward, rec, [two]) == [0.0]  # no single box -> no process credit
    assert call(format_reward, rec, ["no box"]) == [0.0]


def test_calc_anti_gaming():
    rec = rec_for("gst_add")
    ans = rec["target"]["value"]
    assert call(calc_reward, rec, [f"calc: {ans}\n\\boxed{{{ans}}}"]) == [0.0]
    assert call(calc_reward, rec, [f"calc: {ans}*1\n\\boxed{{{ans}}}"]) == [0.0]


def test_process_partial_and_anti_dump():
    rec = rec_for("ci", seed=5)
    vals = [s["value"] for s in rec["steps"][:-1]]
    ans = rec["target"]["value"]
    half = f"1. x = {vals[0]}\n\\boxed{{{ans}}}"
    assert call(process_reward, rec, [half])[0] == pytest.approx(1 / len(vals))
    dump = "\n".join(f"= {i}" for i in range(50)) + "\n" + "\n".join(f"= {v}" for v in vals) + f"\n\\boxed{{{ans}}}"
    assert call(process_reward, rec, [dump]) == [0.0]


def test_process_scores_only_the_continuation():
    rec = rec_for("emi", seed=2)  # 3 steps: monthly_rate, growth_factor, emi
    sol_lines = rec["solution"].splitlines()
    continuation = "\n".join(sol_lines[1:])  # step 1 was given as prefix
    assert call(process_reward, rec, [continuation], n_given=1) == [1.0]
    assert call(correctness_reward, rec, [continuation], n_given=1) == [1.0]
    # expected values exclude the given step and the final answer
    assert len(columns(rec, n_given=1)["expected_values"]) == 1


def test_unanswerable():
    rec = rec_for("emi", missing="n")
    good = rec["solution"]
    assert call(correctness_reward, rec, [good]) == [1.0]
    assert call(calc_reward, rec, [good]) == [0.0]
    assert call(process_reward, rec, [good]) == [0.0]
    assert call(language_reward, rec, [good]) == [1.0]
    assert call(correctness_reward, rec, ["calc: 1+1\n\\boxed{2}"]) == [0.0]


def test_language_detection():
    hi = rec_for("emi", "hi", seed=1)
    en_answer = rec_for("emi", "en", seed=1)["solution"]
    assert call(language_reward, hi, [hi["solution"]]) == [1.0]
    assert call(language_reward, hi, [en_answer]) == [0.0]  # "reason in English, answer in Hindi" blocked
    assert script_share("मासिक EMI = 45,201", "hi") == 1.0  # acronyms ignored
    assert script_share("Monthly rate kitna hai", "hinglish") == 1.0
    assert script_share("", "en") == 0.0
    assert script_share("3. EMI = 45,201", "hi") == 0.0  # acronym-only text still counts as Latin
    assert script_share("3. EMI = 45,201", "en") == 1.0


def test_aligntune_per_sample_adapters():
    from indicfin.rewards import aligntune_reward_specs

    rec = rec_for("emi", "hi", seed=4)
    row = {**columns(rec), "prompt": "p", "reference": "x"}  # AlignTune adds prompt/reference to the row
    specs = aligntune_reward_specs({"correctness_reward": 1.0, "process_reward": 0.3})
    assert [s["weight"] for s in specs] == [1.0, 0.3]
    for s in specs:
        fn = s["params"]["function"]
        assert fn(rec["solution"], **row) == 1.0
        assert fn("\boxed{1}", **row) == 0.0


def test_calc_correct_reward_and_calc_executed():
    from indicfin.evaluation.generate import calc_executed
    from indicfin.rewards import calc_correct_reward
    from indicfin.verifier.verify import verify

    kw = {
        "gold_answer": ["1180.00"],
        "answerable": [True],
        "tol_abs": ["0.5"],
        "tol_rel": ["0.0005"],
        "question_numbers": [["1000", "18"]],
    }
    box = chr(92) + "boxed"  # a backslash, without fighting string escapes
    right_formula_wrong_box = f"1. GST = 180\ncalc: 1000*(1+18/100)\n{box}{{1170}}"
    assert calc_correct_reward(None, [right_formula_wrong_box], **kw) == [1.0]
    assert calc_correct_reward(None, [f"calc: 1180\n{box}{{1180}}"], **kw) == [0.0]  # anti-gaming: no operator
    assert calc_correct_reward(None, [right_formula_wrong_box], **{**kw, "answerable": [False]}) == [0.0]
    fixed = calc_executed(right_formula_wrong_box)
    assert fixed.count(box) == 1 and fixed.endswith(f"{box}{{1180.00}}")
    rec = {
        "answerable": True,
        "target": {"value": "1180.00", "tol_abs": "0.5", "tol_rel": "0.0005"},
        "question_numbers": ["1000", "18"],
    }
    assert not verify(rec, right_formula_wrong_box).correct and verify(rec, fixed).correct
    abstain = f"Rate missing.\n{box}{{INSUFFICIENT}}"
    assert calc_executed(abstain) == abstain

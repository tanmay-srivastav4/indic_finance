from collections import Counter

import pytest

from indicfin.generation.build import build, load_config
from indicfin.rewards import ALL_REWARDS
from indicfin.training.curriculum import build_phase, guided_row, levels

cfg = load_config()
cfg["splits"] = {"rl_pool": cfg["splits"]["rl_pool"]}  # data/ is gitignored: rebuild the pool deterministically
POOL = build(cfg)["rl_pool"]


def by_steps(n):
    return next(r for r in POOL if r["answerable"] and len(r["steps"]) == n)


def test_levels():
    assert levels(by_steps(2)) == {"G2": 1, "G1": 1, "G0": 0}  # n=2: G2 falls back to G1
    assert levels(by_steps(3)) == {"G2": 2, "G1": 1, "G0": 0}  # ceil(3/2)=2
    unans = next(r for r in POOL if not r["answerable"])
    assert levels(unans) == {"G0": 0}


@pytest.mark.parametrize("n", [2, 3, 4])
def test_prefix_plus_gold_continuation_scores_full(n):
    rec = by_steps(n)
    for k in set(levels(rec).values()):
        row = guided_row(rec, k)
        lines = rec["solution"].split("\n")
        assert row["prefix"] == "".join(line + "\n" for line in lines[:k])
        continuation = "\n".join(lines[k:])
        assert row["prefix"] + continuation == rec["solution"]
        kw = {c: [row[c]] for c in row if c not in ("messages", "prefix", "id", "phase")}
        for name, fn in ALL_REWARDS.items():
            r = fn(prompts=["p"], completions=[continuation], **kw)[0]
            want = 0.0 if name == "process_reward" and not row["expected_values"] else 1.0
            assert r == want, (name, n, k)


def test_phase_mix():
    rows = build_phase(POOL, "a", 400, seed=0)
    g = Counter(r["guidance"] > 0 for r in rows)
    assert 0.75 <= g[True] / len(rows) <= 0.85  # 80% guided
    assert sum(r["language"] == "en" for r in rows) / len(rows) >= 0.2  # English anchor
    c = build_phase(POOL, "c", 400, seed=0)
    assert 0.75 <= sum(r["guidance"] == 0 for r in c) / len(c) <= 0.85  # 80% unguided
    unans = sum(not r["answerable"] for r in c if r["guidance"] == 0) / sum(r["guidance"] == 0 for r in c)
    assert 0.10 <= unans <= 0.20
    assert build_phase(POOL, "b", 50, seed=1) == build_phase(POOL, "b", 50, seed=1)  # deterministic

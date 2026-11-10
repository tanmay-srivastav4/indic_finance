from indicfin.evaluation.generate import chat
from indicfin.generation.build import build, load_config
from indicfin.training.rft import jobs, select
from indicfin.training.sft import stage_rows

cfg = load_config()
cfg["splits"] = {"rl_pool": cfg["splits"]["rl_pool"]}
POOL = build(cfg)["rl_pool"][:200]


def test_jobs_and_select_keep_only_verified():
    multi = [r for r in POOL if r["answerable"] and len(r["steps"]) >= 2][:3]
    unans = [r for r in POOL if not r["answerable"]][:2]
    counts = {multi[0]["id"]: 3, multi[1]["id"]: 0, multi[2]["id"]: 8, unans[0]["id"]: 0, unans[1]["id"]: 5}
    js = {j["id"]: j for j in jobs(POOL, counts)}
    assert multi[2]["id"] not in js  # 8/8 dropped
    assert js[multi[0]["id"]]["prefix"] == "" and js[multi[0]["id"]]["n"] == 8
    g = js[multi[1]["id"]]
    assert g["prefix"] and g["n"] == 4 and multi[1]["solution"].startswith(g["prefix"])  # 0/8 -> G1 prompt
    assert js[unans[0]["id"]]["prefix"] == ""  # unanswerable: unguided only

    order = list(js.values())
    comps = []
    for j in order:
        gold = j["solution"][len(j["prefix"]) :]
        comps.append([gold, gold, "calc: 1+1\n\\boxed{2}", "no box"])  # duplicate + wrong + invalid
    rows = select(order, comps)
    assert len(rows) == len(order)  # one deduped accepted sample each
    for r, j in zip(rows, order, strict=True):
        assert r["solution"] == j["solution"].strip()  # guided: prefix + completion = full solution


def test_stage0_is_everything_and_chat_shots():
    rows = [{"tier": t, "i": i} for i, t in enumerate([1, 2, 3, 3])]
    assert sorted(r["i"] for r in stage_rows(rows, 0, seed=0)) == [0, 1, 2, 3]
    m = chat("Q", [("q1", "a1")])
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"] and m[-1]["content"] == "Q"

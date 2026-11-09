import json
from collections import Counter
from pathlib import Path

from indicfin.evaluation.generate import score
from indicfin.generation.build import build, load_config
from indicfin.training.sft import stage_rows, to_sft_jsonl

cfg = load_config()
cfg["splits"] = {k: cfg["splits"][k] for k in ("sft", "dev")}
DATA = build(cfg)
SFT = DATA["sft"]


def test_stage1_is_t1_t2_with_unanswerable():
    s1 = stage_rows(SFT, 1, seed=42)
    assert {r["tier"] for r in s1} == {1, 2}
    assert len(s1) == sum(r["tier"] <= 2 for r in SFT)
    assert any(not r["answerable"] for r in s1)


def test_stage2_upweights_t3_and_replays():
    s2 = stage_rows(SFT, 2, seed=42, t3_weight=2, replay=0.3)
    n3 = sum(r["tier"] == 3 for r in SFT)
    n_easy = sum(r["tier"] <= 2 for r in SFT)
    c = Counter(r["tier"] == 3 for r in s2)
    assert c[True] == 2 * n3 and c[False] == round(0.3 * n_easy)
    assert stage_rows(SFT, 2, seed=42) == s2  # deterministic


def test_sft_jsonl_messages(tmp_path):
    p = to_sft_jsonl(SFT[:3], tmp_path / "x.jsonl")
    rows = [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()]
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant"]
    assert rows[0]["messages"][2]["content"] == SFT[0]["solution"]


def test_score_gold_and_garbage():
    dev = DATA["dev"]
    gold = score(dev, [r["solution"] for r in dev])
    assert gold["accuracy"] == 1.0 and gold["calc_ok"] == 1.0 and gold["abstain_recall"] == 1.0
    assert gold["false_abstain"] == 0.0
    bad = score(dev, ["\\boxed{INSUFFICIENT}"] * len(dev))
    assert bad["abstain_recall"] == 1.0 and bad["false_abstain"] == 1.0

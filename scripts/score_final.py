"""Score the final evaluation (kernel indicfin-15-final) with the AuditKIT harness -> results/metrics/final.json + a
markdown table. Paired comparisons (AuditKIT bootstrap) of every system against the base model and against E1 SFT.

    PYTHONPATH=src python scripts/score_final.py --outputs <dir with out_<system>_<split>.jsonl> [--extra <dir> ...]
"""

import argparse
import json
from pathlib import Path

from indicfin.evaluation.external import score_mcq
from indicfin.evaluation.generate import score
from indicfin.evaluation.harness import run

SYSTEMS = ["base", "sft", "rft", "grpo2_c", "sft3", "grpo3_c"]
NAMES = {
    "base": "E0 base",
    "sft": "E1 SFT",
    "rft": "E2b RFT",
    "grpo2_c": "E2 GRPO run 2",
    "sft3": "E3 SFT-3",
    "grpo3_c": "**final: GRPO-3**",
}
TESTS = ["test_infamily", "test_heldout", "test_abstain"]


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x]


def find(dirs, name):
    for d in dirs:
        if (Path(d) / name).exists():
            return Path(d) / name
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", required=True)
    ap.add_argument("--out", default="results/metrics/final.json")
    a = ap.parse_args()
    res = {"tests": {}, "auditkit": {}, "bbf": {}}
    for split in TESTS:
        recs = jl(f"data/{split}.jsonl")
        runs = {s: jl(f) for s in SYSTEMS if (f := find(a.outputs, f"out_{s}_{split}.jsonl"))}
        res["tests"][split] = {s: score(recs, [o["completion"] for o in outs]) for s, outs in runs.items()}
        rep, _ = run(recs, runs, baseline="base")
        res["auditkit"][split] = rep
    bbf_path = Path("data/bbf_eval.jsonl")  # downloaded separately (notebooks/kaggle/13_bbf)
    bbf = jl(bbf_path) if bbf_path.exists() else []
    for s in SYSTEMS if bbf else []:
        if f := find(a.outputs, f"out_{s}_bbf.jsonl") or find(a.outputs, f"out_{s}_bbf_eval.jsonl"):
            res["bbf"][s] = score_mcq(bbf, [o["completion"] for o in jl(f)])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False), encoding="utf-8")

    t = res["tests"]
    lines = [
        "| System | in-family acc | en / hi / hinglish | model+calc | held-out acc | held-out model+calc | "
        "abstain recall | false-abstain (in-family) | BhashaBench |",
        "|" + "---|" * 9,
    ]
    for s in SYSTEMS:
        if s not in t["test_infamily"]:
            continue
        f, h, ab = t["test_infamily"][s], t["test_heldout"].get(s, {}), t["test_abstain"].get(s, {})
        bl = f["by_language"]
        lines.append(
            f"| {NAMES[s]} | {f['accuracy']:.3f} | {bl['en']:.2f} / {bl['hi']:.2f} / {bl['hinglish']:.2f} | "
            f"{f['calc_exec_accuracy']:.3f} | {h.get('accuracy', 0):.3f} | {h.get('calc_exec_accuracy', 0):.3f} | "
            f"{ab.get('accuracy', 0):.3f} | {f['false_abstain']:.3f} | "
            f"{res['bbf'][s]['accuracy']:.3f} |"
            if s in res["bbf"]
            else f"| {NAMES[s]} | {f['accuracy']:.3f} | {bl['en']:.2f} / {bl['hi']:.2f} / {bl['hinglish']:.2f} | "
            f"{f['calc_exec_accuracy']:.3f} | {h.get('accuracy', 0):.3f} | {h.get('calc_exec_accuracy', 0):.3f} | "
            f"{ab.get('accuracy', 0):.3f} | {f['false_abstain']:.3f} | – |"
        )
    table = "\n".join(lines)
    Path(a.out).with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    print(table)
    for split in TESTS:
        print(split, json.dumps(res["auditkit"][split].get("vs_base", {}), default=str)[:1500])


if __name__ == "__main__":
    main()

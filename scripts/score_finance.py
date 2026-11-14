"""Score the finance benchmark run (kernel indicfin-21-finance): base vs final model, same prompts and scoring.
Adds our frozen IndicFin test results (results/metrics/final.json) so all finance evidence is in one table.
Paired comparison per benchmark: exact McNemar test on the items both models answered.

    PYTHONPATH=src python scripts/score_finance.py --outputs <dir with base__*.jsonl, grpo__*.jsonl, rows__*.jsonl>
"""

import argparse
import csv
import json
from math import comb
from pathlib import Path

from indicfin.evaluation.benchmarks import correct

BENCH = ["FinQA", "ConvFinQA", "BhashaBench-Finance (en)", "BhashaBench-Finance (hi)"]
WHAT = {
    "FinQA": "Calculations over US company reports (text + tables), English",
    "ConvFinQA": "Multi-turn calculations over company reports, English",
    "BhashaBench-Finance (en)": "Indian finance-exam quantitative MCQs, English",
    "BhashaBench-Finance (hi)": "Indian finance-exam quantitative MCQs, Hindi",
    "IndicFin test (in-family)": "Our task: GST/discount/interest/EMI, en+hi+Hinglish, unseen problems",
    "IndicFin test (held-out types)": "Our task: two problem types never trained on",
    "IndicFin test (missing information)": "Our task: says INSUFFICIENT when a number is missing",
}


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x]


def mcnemar(b: int, c: int) -> float:
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--final", default="results/metrics/final.json")
    ap.add_argument("--out", default="results/metrics/finance_benchmarks.csv")
    a = ap.parse_args()
    d = Path(a.outputs)
    out = []
    for b in BENCH:
        if not (d / f"grpo__{b}.jsonl").exists() or not (d / f"base__{b}.jsonl").exists():
            print("missing", b)
            continue
        rows = jl(d / f"rows__{b}.jsonl")
        base = {o["id"]: o["completion"] for o in jl(d / f"base__{b}.jsonl")}
        ours = {o["id"]: o["completion"] for o in jl(d / f"grpo__{b}.jsonl")}
        cb = [correct(r, base[r["id"]]) for r in rows]
        co = [correct(r, ours[r["id"]]) for r in rows]
        n = len(rows)
        win = sum(o and not x for x, o in zip(cb, co, strict=True))
        loss = sum(x and not o for x, o in zip(cb, co, strict=True))
        out.append(
            {
                "benchmark": b,
                "what": WHAT[b],
                "problems": n,
                "base_accuracy": round(100 * sum(cb) / n, 2),
                "our_grpo_accuracy": round(100 * sum(co) / n, 2),
                "change_pts": round(100 * (sum(co) - sum(cb)) / n, 2),
                "ours_right_base_wrong": win,
                "base_right_ours_wrong": loss,
                "mcnemar_p": round(mcnemar(win, loss), 4),
            }
        )
    fin = json.loads(Path(a.final).read_text(encoding="utf-8"))
    for split, label in (
        ("test_infamily", "IndicFin test (in-family)"),
        ("test_heldout", "IndicFin test (held-out types)"),
        ("test_abstain", "IndicFin test (missing information)"),
    ):
        t = fin["tests"][split]
        bs, gs = t["base"], t["grpo3_c"]
        sig = fin["auditkit"][split]["vs_base"]["grpo3_c"]["accuracy"]
        out.append(
            {
                "benchmark": label,
                "what": WHAT[label],
                "problems": gs["n"],
                "base_accuracy": round(100 * bs["accuracy"], 2),
                "our_grpo_accuracy": round(100 * gs["accuracy"], 2),
                "change_pts": round(100 * (gs["accuracy"] - bs["accuracy"]), 2),
                "ours_right_base_wrong": "",
                "base_right_ours_wrong": "",
                "mcnemar_p": f"bootstrap p={sig['p_value']}",
            }
        )
    for r in out:
        print(
            f"{r['benchmark']:36s} n={r['problems']:5} base={r['base_accuracy']:6.2f} ours={r['our_grpo_accuracy']:6.2f} "
            f"change={r['change_pts']:+6.2f} p={r['mcnemar_p']}"
        )
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(a.out)


if __name__ == "__main__":
    main()

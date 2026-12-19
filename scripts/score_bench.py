"""Score the public benchmark run (kernel indicfin-20-bench) and write results/metrics/benchmarks.csv.

Setup: greedy decoding, one shared prompt, answers checked with Math-Verify. Intervals are 95% Wilson intervals.
IndicFin dev is scored with our own verifier (project system prompt, per-item tolerance, INSUFFICIENT for unanswerable).

    PYTHONPATH=src python scripts/score_bench.py --outputs <dir with grpo__*.jsonl and rows__*.jsonl>
"""

import argparse
import csv
import json
import math
from pathlib import Path

from indicfin.evaluation.benchmarks import correct
from indicfin.evaluation.generate import calc_executed
from indicfin.verifier.verify import verify

ORDER = [
    "GSM8K",
    "MATH-500",
    "MGSM (10 langs)",
    "SVAMP",
    "ASDiv",
    "GSM-Hard",
    "GSM-Plus",
    "Minerva Math",
    "OlympiadBench",
    "AMC 2023",
    "AIME 2024",
    "AIME 2025",
    "IndicFin dev",
]


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x]


def ci95(k, n):  # Wilson interval, in points
    if n == 0:
        return (0.0, 0.0)
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * max(0.0, c - h), 1), round(100 * (c + h), 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--out", default="results/metrics/benchmarks.csv")
    a = ap.parse_args()
    d = Path(a.outputs)
    rows_out, extra = [], {}
    for b in ORDER:
        f_rows, f_out = d / f"rows__{b}.jsonl", d / f"grpo__{b}.jsonl"
        if not f_out.exists():
            print("missing", b)
            continue
        rows, outs = jl(f_rows), {o["id"]: o["completion"] for o in jl(f_out)}
        if b == "IndicFin dev":
            res = [verify(r, outs[r["id"]]).correct for r in rows]
            calc = [verify(r, calc_executed(outs[r["id"]])).correct for r in rows]
            extra[b] = {
                "model_plus_calculator": round(100 * sum(calc) / len(calc), 2),
                "abstain": round(
                    100
                    * sum(ok for r, ok in zip(rows, res) if not r["answerable"])
                    / max(1, sum(not r["answerable"] for r in rows)),
                    2,
                ),
            }
        else:
            res = [correct(r, outs[r["id"]]) for r in rows]
        k, n = sum(res), len(res)
        ours = round(100 * k / n, 2)
        rows_out.append(
            {
                "benchmark": b,
                "problems": n,
                "accuracy": ours,
                "ci95_low": ci95(k, n)[0],
                "ci95_high": ci95(k, n)[1],
                "note": f"model+calculator {extra[b]['model_plus_calculator']}%, abstain {extra[b]['abstain']}%"
                if b in extra
                else "",
            }
        )
        print(f"{b:18s} n={n:5d} accuracy={ours:6.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(a.out)


if __name__ == "__main__":
    main()

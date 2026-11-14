"""Score the public benchmark run (kernel indicfin-20-bench) and write results/metrics/benchmarks.csv.

Columns follow the teammate's sheet. base_accuracy and teammate_grpo_accuracy are the numbers the teammate provided
(their harness: greedy, one shared prompt, Math-Verify); our_grpo_accuracy is measured here with the same kind of setup.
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
# teammate-provided (screenshot of their table / dashboard, 14 Nov 2026): problems, base, their GRPO
PROVIDED = {
    "GSM8K": (1319, 72.55, 77.48),
    "MATH-500": (500, 28.20, 29.00),
    "MGSM (10 langs)": (2500, 58.44, 66.76),
    "SVAMP": (300, 78.33, 85.00),
    "ASDiv": (2167, 82.69, 84.22),
    "GSM-Hard": (1319, 26.76, 31.08),
    "GSM-Plus": (2100, 55.95, 62.71),
    "Minerva Math": (272, 10.29, 11.76),
    "OlympiadBench": (581, 7.40, 10.15),
    "AMC 2023": (40, 2.50, 17.50),
    "AIME 2024": (30, 0.00, 0.00),
    "AIME 2025": (30, 0.00, 0.00),
    "IndicFin dev": (150, 16.67, 16.67),
}


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x]


def ci95(k, n):  # Wilson interval, in points
    if n == 0:
        return (0.0, 0.0)
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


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
        pn, base, mate = PROVIDED[b]
        rows_out.append(
            {
                "benchmark": b,
                "problems": n,
                "base_accuracy": base,
                "teammate_grpo_accuracy": mate,
                "our_grpo_accuracy": ours,
                "our_ci95_low": ci95(k, n)[0],
                "our_ci95_high": ci95(k, n)[1],
                "change_our_grpo_minus_base_pts": round(ours - base, 2),
                "change_teammate_grpo_minus_base_pts": round(mate - base, 2),
                "our_minus_teammate_pts": round(ours - mate, 2),
                "note": ("" if n == pn else f"problems {n} vs {pn} in provided table")
                + (
                    f"; model+calculator {extra[b]['model_plus_calculator']}%, abstain {extra[b]['abstain']}%"
                    if b in extra
                    else ""
                ),
            }
        )
        print(f"{b:18s} n={n:5d} ours={ours:6.2f} base={base:6.2f} mate={mate:6.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(a.out)


if __name__ == "__main__":
    main()

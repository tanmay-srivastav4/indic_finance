"""AuditKIT evaluation harness (spec 10): our verifier as AuditKIT scorers over saved generations.

Generation runs on Kaggle (indicfin.evaluation.batch, greedy, same system prompt for every system); scoring and the
paired comparisons run anywhere through AuditKIT (`model="precomputed"`), so every reported number goes through one
harness and one verifier. RunComparison gives per-metric deltas with AuditKIT's paired bootstrap.

    python -m indicfin.evaluation.harness --split data/select.jsonl --runs sft=out_sft_select.jsonl grpo=out_grpo.jsonl
"""

import argparse
import json
from pathlib import Path

from indicfin.evaluation.generate import calc_executed
from indicfin.verifier.verify import verify


def _jsonl(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x]


def scorers():
    import auditkit as ak
    from auditkit.scorers import scorer
    from auditkit.types import Direction

    def rec(sample):
        return sample.metadata["record"]

    @scorer(direction=Direction.MAXIMIZE, name="accuracy")
    def accuracy(sample, output):
        return float(verify(rec(sample), output).correct)

    @scorer(direction=Direction.MAXIMIZE, name="model_plus_calculator")
    def model_plus_calculator(sample, output):
        return float(verify(rec(sample), calc_executed(output)).correct)

    @scorer(direction=Direction.MAXIMIZE, name="format_valid")
    def format_valid(sample, output):
        return float(verify(rec(sample), output).valid_format)

    @scorer(direction=Direction.MAXIMIZE, name="calc_ok")
    def calc_ok(sample, output):
        return float(bool(verify(rec(sample), output).calc_ok))

    @scorer(direction=Direction.MINIMIZE, name="false_abstain")
    def false_abstain(sample, output):
        return float(verify(rec(sample), output).reason == "false_abstain")

    del ak
    return [accuracy, model_plus_calculator, format_valid, calc_ok, false_abstain]


def samples(records: list[dict], outputs: list[dict]):
    from auditkit import Sample

    by_id = {o["id"]: o["completion"] for o in outputs}
    return [
        Sample(
            input=r["question"],
            target=str(r["target"]["value"]),
            id=r["id"],
            task=f"{r['task_family']}/{r['language']}" + ("" if r["answerable"] else "/unanswerable"),
            metadata={"record": r},
            actual_output=by_id[r["id"]],
        )
        for r in records
        if r["id"] in by_id
    ]


def run(records: list[dict], runs: dict[str, list[dict]], baseline: str | None = None) -> dict:
    import auditkit as ak

    results = {
        name: ak.evaluate(
            samples(records, outs),
            model="precomputed",
            scorers=scorers(),
            cache=False,
            experiment_name=f"indicfin-{name}",
        )
        for name, outs in runs.items()
    }
    report = {"runs": {n: r.summary() if hasattr(r, "summary") else str(r) for n, r in results.items()}}
    if baseline:
        report["vs_" + baseline] = {}
        for n, r in results.items():
            if n != baseline:
                cmp = ak.compare(results[baseline], r)
                report["vs_" + baseline][n] = {m: cmp.significance(m) for m in ("accuracy", "model_plus_calculator")}
    return report, results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="name=path/to/outputs.jsonl")
    ap.add_argument("--baseline")
    ap.add_argument("--out")
    a = ap.parse_args()
    runs = {k: _jsonl(v) for k, v in (x.split("=", 1) for x in a.runs)}
    report, _ = run(_jsonl(a.split), runs, a.baseline)
    text = json.dumps(report, indent=1, default=str, ensure_ascii=False)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

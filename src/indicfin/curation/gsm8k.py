"""GSM8K train -> our answer format, curated with CuratorKIT (general-maths replay against forgetting).

SFT on finance templates alone cost ~13 pts GSM8K-en / ~11 pts GSM8K-hi (select run, 11 Nov). E3 mixes ~25% general
maths into SFT and ~20% into GRPO. GSM8K solutions carry calculator annotations <<expr=value>>; we turn them into
numbered steps, compose ONE calc expression for the final answer by substituting earlier results, and keep a
problem only if our verifier accepts the converted solution (boxed == gold, calc_ok under the anti-gaming rule).

CuratorKIT does the curation run: our converter + numeric gate is its `preprocessing_fn`, then length filters, minhash
near-duplicate removal and export with provenance (manifest, rejected.jsonl, dataset card).

    python -m indicfin.curation.gsm8k --raw data/raw/gsm8k_train.jsonl --out data
"""

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path

from indicfin.calc.sandbox import evaluate
from indicfin.verifier.verify import verify

ANN = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
NUM = re.compile(r"\d+(?:\.\d+)?")
BOX = chr(92) + "boxed"  # backslash + boxed


def _numbers(text: str) -> list[str]:
    return NUM.findall(text.replace(",", ""))


def _compose(anns: list[tuple[str, str]]) -> str:
    """One expression for the last result: numbers equal to an earlier result are replaced by its expression."""
    composed: list[tuple[str, str]] = []  # (value, expression)
    for expr, val in anns:

        def sub(m, prev=tuple(composed)):
            for v, e in reversed(prev):
                if Decimal(m.group()) == Decimal(v):
                    return f"({e})"
            return m.group()

        composed.append((val.strip(), NUM.sub(sub, expr.replace(" ", ""))))
    return composed[-1][1]


def convert(raw: dict, idx: int) -> dict | None:
    """GSM8K row -> indicfin-style record, or None if it cannot be expressed/verified in our format."""
    q, a = raw["question"], raw["answer"]
    if "####" not in a:
        return None
    gold = a.split("####")[-1].strip().replace(",", "")
    lines = [ln.strip() for ln in a.split("####")[0].strip().split("\n") if ln.strip()]
    anns = [(e, v) for ln in lines for e, v in ANN.findall(ln)]
    if not anns or len(lines) > 8:
        return None
    try:
        Decimal(gold)
        vals = [Decimal(v.strip()) for _, v in anns]
    except ArithmeticError:
        return None
    calc = _compose(anns)
    if len(calc) > 200 or evaluate(calc) is None:
        return None
    steps = [ANN.sub("", ln) for ln in lines]
    solution = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)) + f"\ncalc: {calc}\n{BOX}{{{gold}}}"
    rec = {
        "id": f"gsm8k-{idx:05d}",
        "group_id": f"gsm8k-{idx:05d}",
        "task_family": "gsm8k",
        "tier": 0,
        "language": "en",
        "question": q,
        "answerable": True,
        "target": {"type": "number", "value": gold, "tol_abs": "0.01", "tol_rel": "0"},
        "question_numbers": _numbers(q),
        "reference_calc": calc,
        "steps": [{"kind": "step", "expr": e.strip(), "value": str(v)} for (e, _), v in zip(anns, vals, strict=True)],
        "solution": solution,
        "source": "gsm8k",
    }
    v = verify(rec, solution)
    return rec if v.correct and v.calc_ok else None


def _preprocess(raw: dict):
    from curatorkit import DataSample

    idx = int(raw.get("_idx", 0))
    rec = convert(raw, idx)
    if rec is None:
        return None  # CuratorKIT logs it as rejected (preprocessing_fn_returned_none)
    return DataSample(
        source_uri="openai/gsm8k/train",
        instruction=rec["question"],
        output=rec["solution"],
        task_type="instruction_following",
        metadata={"record": rec},
    )


def curate(raw_path: str, out_dir: str) -> list[dict]:
    from curatorkit import Curator, CuratorConfig

    rows = [json.loads(x) for x in Path(raw_path).read_text(encoding="utf-8").split("\n") if x]
    indexed = Path(out_dir) / "gsm8k_train_indexed.jsonl"
    indexed.write_text("".join(json.dumps({**r, "_idx": i}) + "\n" for i, r in enumerate(rows)), encoding="utf-8")
    cfg = CuratorConfig(
        dataset=str(indexed),
        preprocessing_fn=_preprocess,
        min_tokens=10,
        max_tokens=1024,
        dedup="minhash",
        minhash_threshold=0.85,
        clean=False,  # never touch a verified solution string
        output_dir=str(Path(out_dir) / "curated_gsm8k"),
        name="indicfin_gsm8k_replay",
    )
    res = Curator(cfg).run()
    print(res.summary())
    recs = [s.metadata["record"] for s in res.passed]
    for r in recs:  # the exported text must still verify after the pipeline
        assert verify(r, r["solution"]).correct, r["id"]
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/gsm8k_train.jsonl")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    recs = curate(a.raw, a.out)
    out = Path(a.out) / "gsm8k_replay.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    print(out, len(recs))


if __name__ == "__main__":
    main()

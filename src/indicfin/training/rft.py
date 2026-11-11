"""Rejection-sampling fine-tuning, co-main reward-based method (spec 8.6).

    sample the SFT model 8x per unguided-pool problem (difficulty pass count 1-7, incl. unanswerable)
           and 4x per G1 prompt (first gold step given) of the 0/8 problems
    keep   correct and (calc_ok or not answerable)   <- the same verifier that is the GRPO reward
    guided samples are stored as prefix + completion = one full solution
    dedupe (problem, normalised solution), then SFT 1 epoch from the SFT adapter (lr 5e-5)

Kaggle: sampling via `python -m indicfin.training.rft sample ...` (one process per GPU), then train() in-notebook.
"""

import argparse
import json
from pathlib import Path

from indicfin.training.curriculum import guided_row, levels
from indicfin.verifier.verify import verify


def jobs(pool: list[dict], pass_counts: dict[str, int], n_unguided: int = 8, n_guided: int = 4) -> list[dict]:
    """Sampling jobs: rows with `prefix` ('' when unguided) and `n` samples, from the difficulty-filtered pool."""
    out = []
    for r in pool:
        pc = pass_counts.get(r["id"])
        if pc is None or pc == 8:
            continue
        if 0 < pc < 8 or "G0" in levels({**r, "pass_count": pc}):
            out.append({**r, "prefix": "", "n": n_unguided})
        else:  # 0/8 answerable multi-step: lightly guided
            out.append({**r, "prefix": guided_row(r, levels(r)["G1"])["prefix"], "n": n_guided})
    return out


def keep(job: dict, completion: str) -> str | None:
    """Full solution text if the sample passes the verifier gate, else None."""
    v = verify(job, completion)
    if v.correct and (v.calc_ok or not job["answerable"]):
        return (job["prefix"] + completion).strip()
    return None


def select(jobs_: list[dict], completions: list[list[str]]) -> list[dict]:
    """Accepted, de-duplicated SFT rows ({id, tier, question, solution}) from per-job completion lists."""
    seen, rows = set(), []
    for j, comps in zip(jobs_, completions, strict=True):
        for c in comps:
            sol = keep(j, c)
            key = (j["id"], " ".join(sol.split()) if sol else None)
            if sol and key not in seen:
                seen.add(key)
                rows.append({"id": j["id"], "tier": j["tier"], "question": j["question"], "solution": sol})
    return rows


def _sample(adapter: str, jobs_path: str, out: str, max_new_tokens: int) -> None:
    from unsloth import FastLanguageModel

    from indicfin.evaluation.generate import generate
    from indicfin.training.sft import _load_adapter

    js = [json.loads(x) for x in Path(jobs_path).read_text(encoding="utf-8").split("\n") if x]
    model, tok = _load_adapter(adapter, 768)
    FastLanguageModel.for_inference(model)
    with open(out, "w", encoding="utf-8") as fh:
        for n in sorted({j["n"] for j in js}):
            group = [j for j in js if j["n"] == n]
            for i in range(0, len(group), 50):  # flush per chunk so a timeout keeps partial results
                chunk = group[i : i + 50]
                comps = generate(model, tok, chunk, max_new_tokens, batch_size=64 // n, n=n, temperature=0.9)
                for k, j in enumerate(chunk):
                    fh.write(json.dumps({"id": j["id"], "completions": comps[k * n : (k + 1) * n]}, ensure_ascii=False))
                    fh.write("\n")
                fh.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--adapter", required=True)
    s.add_argument("--jobs", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--max_new_tokens", type=int, default=320)
    a = ap.parse_args()
    _sample(a.adapter, a.jobs, a.out, a.max_new_tokens)


if __name__ == "__main__":
    main()

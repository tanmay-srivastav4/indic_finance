"""VeRC-GRPO guided prompts and phases (spec 8.5).

A problem with n code-generated steps yields G2 (first ceil(n/2) steps given; n>=3, else G1), G1 (first step
given; n>=2) and G0 (nothing given). Unanswerable problems are G0 only. The prefix goes in the ASSISTANT turn
(prefill): prompt = chat_template([system, user], add_generation_prompt=True) + prefix, built on Kaggle where the
tokenizer lives (see prompt_text). Rewards then score only the model's continuation.

Phases: A 80% G2 + 20% G0 | B 80% G1 + 20% (G2 + G0) replay | C 80% G0 + 20% G1 replay.
G0 shares keep ~15% unanswerable; every phase keeps >= 20% English (IRIS "English anchor").

    python -m indicfin.training.curriculum --pool data/rl_pool.jsonl --pass_counts data/pass_counts.json --sizes a=120,b=160,c=320
"""

import argparse
import json
import math
import random
from pathlib import Path

from indicfin.prompts import messages
from indicfin.rewards import columns

MIX = {"a": {"G2": 0.8, "G0": 0.2}, "b": {"G1": 0.8, "G2": 0.1, "G0": 0.1}, "c": {"G0": 0.8, "G1": 0.2}}
UNANSWERABLE_IN_G0 = 0.15
MIN_ENGLISH = 0.2


def levels(rec: dict) -> dict[str, int]:
    n = len(rec["steps"])
    if not rec["answerable"] or n < 2:
        return {"G0": 0}
    out = {"G2": math.ceil(n / 2) if n >= 3 else 1, "G1": 1, "G0": 0}
    if rec.get("pass_count") == 0:  # difficulty filter: unsolved unguided -> guided levels only (spec 8.4)
        del out["G0"]
    return out


def _messages(rec: dict) -> list[dict]:
    """Finance items get the project system prompt; "general" items (E4 replay) the neutral benchmark prompt."""
    if rec.get("profile") == "general":
        from indicfin.evaluation.benchmarks import GENERAL_SYSTEM

        return [{"role": "system", "content": GENERAL_SYSTEM}, {"role": "user", "content": rec["question"]}]
    return messages(rec["question"])


def guided_row(rec: dict, k: int, phase: str = "") -> dict:
    lines = rec["solution"].split("\n")
    return {
        "id": rec["id"],
        "phase": phase,
        "messages": _messages(rec),
        "prefix": "".join(line + "\n" for line in lines[:k]),
        **columns(rec, n_given=k),
    }


def prompt_text(row: dict, tokenizer) -> str:
    """Kaggle side: chat-templated system+user turns, then the guided prefix inside the assistant turn."""
    return tokenizer.apply_chat_template(row["messages"], add_generation_prompt=True, tokenize=False) + row["prefix"]


def _sample(items: list[dict], n: int, rng: random.Random, boost: dict[str, float] | None) -> list[dict]:
    """Sample without replacement; `boost` = per-family weights (weighted reservoir: key = u ** (1 / w))."""
    if not boost:
        return rng.sample(items, n)
    keyed = sorted(items, key=lambda r: rng.random() ** (1 / boost.get(r["task_family"], 1.0)), reverse=True)
    return keyed[:n]


def _draw(pool: list[dict], level: str, n: int, rng: random.Random, phase: str, boost=None) -> list[dict]:
    eligible = [r for r in pool if level in levels(r)]
    if level == "G0":  # keep ~15% unanswerable inside the unguided share
        ans = [r for r in eligible if r["answerable"]]
        una = [r for r in eligible if not r["answerable"]]
        n_u = round(n * UNANSWERABLE_IN_G0)
        picks = rng.sample(una, min(n_u, len(una))) + _sample(ans, n - min(n_u, len(una)), rng, boost)
    else:
        picks = _sample(eligible, n, rng, boost)
    return [guided_row(r, levels(r)[level], phase) for r in picks]


def build_phase(
    pool: list[dict],
    phase: str,
    size: int,
    seed: int,
    boost: dict[str, float] | None = None,
    extra: list[dict] | None = None,
    extra_share: float = 0.0,
) -> list[dict]:
    """`extra` (e.g. GSM8K replay records) fills `extra_share` of the phase as unguided prompts (E3)."""
    rng = random.Random(f"{seed}-{phase}")
    n_extra = round(size * extra_share) if extra else 0
    rows: list[dict] = [guided_row(r, 0, phase) for r in rng.sample(extra, n_extra)] if n_extra else []
    for level, share in MIX[phase].items():
        rows += _draw(pool, level, round((size - n_extra) * share), rng, phase, boost)
    rng.shuffle(rows)
    en = sum(r["language"] == "en" for r in rows) / max(len(rows), 1)
    assert en >= MIN_ENGLISH, f"phase {phase}: English share {en:.2f} < {MIN_ENGLISH}"
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/rl_pool.jsonl")
    ap.add_argument("--sizes", default="a=120,b=160,c=320", help="prompts per phase (steps x prompts/step)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    ap.add_argument("--pass_counts", help="difficulty-filter output (pass_counts.json); restricts and tags the pool")
    ap.add_argument("--boost", default="", help="family sampling weights, e.g. emi=3,ci=2")
    ap.add_argument("--name", default="grpo", help="output file prefix: <out>/<name>_<phase>.jsonl")
    ap.add_argument("--extra", help="jsonl of extra records (GSM8K replay) mixed in as unguided prompts")
    ap.add_argument("--extra_share", type=float, default=0.0)
    a = ap.parse_args()
    boost = {k: float(v) for k, v in (x.split("=") for x in a.boost.split(",") if x)}
    extra = [json.loads(x) for x in Path(a.extra).read_text(encoding="utf-8").split("\n") if x] if a.extra else None
    pool = [json.loads(x) for x in Path(a.pool).read_text(encoding="utf-8").split("\n") if x]
    if a.pass_counts:
        from indicfin.training.difficulty import apply

        pool = apply(pool, json.loads(Path(a.pass_counts).read_text(encoding="utf-8")))
    for part in a.sizes.split(","):
        phase, size = part.split("=")
        rows = build_phase(pool, phase, int(size), a.seed, boost, extra, a.extra_share)
        out = Path(a.out) / f"{a.name}_{phase}.jsonl"
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(out, len(rows))


if __name__ == "__main__":
    main()

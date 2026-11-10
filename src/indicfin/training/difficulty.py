"""Difficulty filter (spec 8.4): sample the SFT model 8x per rl_pool problem, unguided, temp 0.9.

    8/8 solved -> dropped (nothing to learn)
    1-7/8      -> eligible everywhere (unguided phase C and guided phases A/B)
    0/8        -> guided levels only (G2/G1); never an unguided G0 prompt (would be an all-zero group)
Unanswerable problems only have G0, so for them only 8/8 drops.

Kaggle: sample(model, tok, rows) -> {id: n_correct}. Locally: apply(pool, pass_counts) feeds curriculum.build_phase.
"""

import random
from collections import Counter

from indicfin.verifier.verify import verify

N_SAMPLES = 8


def candidates(pool: list[dict], size: int, seed: int) -> list[dict]:
    return random.Random(f"{seed}-difficulty").sample(pool, min(size, len(pool)))


def sample(model, tokenizer, rows: list[dict], max_new_tokens: int = 320, batch_size: int = 8) -> dict[str, int]:
    from indicfin.evaluation.generate import generate

    comps = generate(model, tokenizer, rows, max_new_tokens, batch_size, n=N_SAMPLES, temperature=0.9)
    return {
        r["id"]: sum(verify(r, c).correct for c in comps[i * N_SAMPLES : (i + 1) * N_SAMPLES])
        for i, r in enumerate(rows)
    }


def apply(pool: list[dict], pass_counts: dict[str, int]) -> list[dict]:
    """Keep scored, not-always-solved problems; tag each with its pass count (read by curriculum.levels)."""
    return [{**r, "pass_count": pass_counts[r["id"]]} for r in pool if pass_counts.get(r["id"], N_SAMPLES) < N_SAMPLES]


def histogram(pass_counts: dict[str, int]) -> dict[int, int]:
    return dict(sorted(Counter(pass_counts.values()).items()))

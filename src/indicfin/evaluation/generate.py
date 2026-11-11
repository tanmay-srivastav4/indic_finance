"""Greedy batched generation + verifier scoring (used for dev checks during training and for E0/E-final evals).

Same system prompt + chat template for every system (spec 10). Torch/transformers are imported lazily so the
scoring half is usable (and tested) without a GPU.
"""

import re
from collections import defaultdict

from indicfin.calc.sandbox import evaluate, extract_calc
from indicfin.prompts import messages
from indicfin.verifier.verify import completion_text, verify

BOX = re.compile(r"\\boxed\{(?:[^{}]|\{[^{}]*\})*\}")


def calc_executed(completion) -> str:
    """'Model + calculator' system: the final answer is the sandbox value of the model's own calc line (when it has
    one that evaluates); otherwise the model's boxed answer is kept. Scored with the same verifier."""
    text = completion_text(completion)
    expr = extract_calc(text)
    value = evaluate(expr) if expr else None
    if value is None:
        return text
    return BOX.sub("", text) + f"\n\\boxed{{{value:.2f}}}"


def stop_ids(tokenizer) -> list[int]:
    """Token ids that end an answer. Tiny Aya ends a turn with <|END_RESPONSE|><|END_OF_TURN_TOKEN|>, but the loaded
    generation_config's eos id differs from the tokenizer's end-of-turn id, so without these generate() repeats
    <|END_OF_TURN_TOKEN|> up to max_new_tokens (found by the throughput run: 400 tokens vs ~26)."""
    ids = {tokenizer.eos_token_id}
    for t in ("<|END_OF_TURN_TOKEN|>", "<|END_RESPONSE|>"):
        i = tokenizer.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tokenizer.unk_token_id:
            ids.add(i)
    return sorted(i for i in ids if i is not None)


def chat(question: str, shots: list[tuple[str, str]] = ()) -> list[dict]:
    """System prompt, optional few-shot (question, solution) turns, then the question."""
    m = messages(question)
    return m[:1] + [t for q, a in shots for t in messages(q, a)[1:]] + m[1:]


def generate(
    model,
    tokenizer,
    rows: list[dict],
    max_new_tokens: int = 400,
    batch_size: int = 16,
    n: int = 1,
    temperature=None,
    shots: list[tuple[str, str]] = (),
) -> list[str]:
    """Greedy by default; with `temperature`, samples `n` completions per row (row-major: n for row 0, then row 1...).
    A row's optional `prefix` is prefilled into the assistant turn (guided prompts); completions exclude it."""
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    outs: list[str] = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        texts = [
            tokenizer.apply_chat_template(chat(r["question"], shots), add_generation_prompt=True, tokenize=False)
            + r.get("prefix", "")
            for r in chunk
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=stop_ids(tokenizer),
                **(
                    {"do_sample": True, "temperature": temperature, "top_p": 1.0, "num_return_sequences": n}
                    if temperature
                    else {"do_sample": False}
                ),
            )
        outs += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return outs


def score(rows: list[dict], completions: list[str]) -> dict:
    """Accuracy overall / per language / per family, format validity, calc-ok, abstention stats."""
    res = [verify(r, c) for r, c in zip(rows, completions, strict=True)]
    by_lang, by_fam = defaultdict(list), defaultdict(list)
    for r, v in zip(rows, res, strict=True):
        by_lang[r["language"]].append(v.correct)
        by_fam[r["task_family"]].append(v.correct)
    ans = [v for r, v in zip(rows, res, strict=True) if r["answerable"]]
    una = [v for r, v in zip(rows, res, strict=True) if not r["answerable"]]

    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    return {
        "n": len(rows),
        "accuracy": mean([v.correct for v in res]),
        "by_language": {k: mean(v) for k, v in sorted(by_lang.items())},
        "by_family": {k: mean(v) for k, v in sorted(by_fam.items())},
        "format_valid": mean([v.valid_format for v in res]),
        "calc_ok": mean([v.calc_ok is True for v in ans]),
        "abstain_recall": mean([v.correct for v in una]),
        "false_abstain": mean([v.reason == "false_abstain" for v in ans]),
        "calc_exec_accuracy": mean(
            [verify(r, calc_executed(c)).correct for r, c in zip(rows, completions, strict=True)]
        ),
        "reasons": dict(sorted({k: sum(v.reason == k for v in res) for k in {v.reason for v in res}}.items())),
    }

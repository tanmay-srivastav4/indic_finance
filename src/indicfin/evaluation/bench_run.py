"""Generate answers for the public benchmark suite with vLLM (one process per GPU).

    python -m indicfin.evaluation.bench_run --models base=CohereLabs/tiny-aya-global sft=/path grpo=/path \
        --benchmarks GSM8K "MATH-500" --out /kaggle/working/bench
Greedy, same prompt for every model: GENERAL_SYSTEM for the public sets; our project system prompt for IndicFin dev.
Writes <out>/<model>__<benchmark>.jsonl with {id, completion}; scoring is separate (benchmarks.correct / verify).
"""

import argparse
import json
import time
from pathlib import Path

from indicfin.evaluation.benchmarks import FIN_SYSTEM, GENERAL_SYSTEM, SPEC, load
from indicfin.prompts import SYSTEM_PROMPT

BASE = "CohereLabs/tiny-aya-global"


def rows_for(name: str, indicfin_dev: str | None) -> tuple[list[dict], str, int]:
    if name in ("IndicFin dev", "IndicFin select"):  # our splits: project system prompt, scored with our verifier
        import glob

        path = indicfin_dev if name == "IndicFin dev" else glob.glob("/kaggle/input/**/select.jsonl", recursive=True)[0]
        rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x]
        return rows, SYSTEM_PROMPT, 400
    system = FIN_SYSTEM if SPEC[name][0] == "fin" else GENERAL_SYSTEM
    return load(name), system, SPEC[name][1]


def main() -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path")
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--indicfin_dev")
    ap.add_argument("--max_model_len", type=int, default=3072)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    stop = [tok.convert_tokens_to_ids(t) for t in ("<|END_OF_TURN_TOKEN|>", "<|END_RESPONSE|>")]
    data = {b: rows_for(b, a.indicfin_dev) for b in a.benchmarks}

    def prompt(system, q):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": q}]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    for b, (rows, system, max_new) in list(data.items()):  # drop prompts that cannot fit (same for every model)
        keep = [r for r in rows if len(tok(prompt(system, r["question"]))["input_ids"]) <= a.max_model_len - max_new]
        if len(keep) < len(rows):
            print(f"{b}: {len(rows) - len(keep)} of {len(rows)} prompts longer than the context window, dropped")
        data[b] = (keep, system, max_new)
    for b, (rows, _, _) in data.items():  # questions + gold saved next to the outputs, for offline scoring
        (out / f"rows__{b}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
    for name, path in (m.split("=", 1) for m in a.models):
        llm = LLM(
            model=path, tokenizer=BASE, dtype="half", max_model_len=a.max_model_len, gpu_memory_utilization=0.88, seed=0
        )
        for b, (rows, system, max_new) in data.items():
            f = out / f"{name}__{b}.jsonl"
            if f.exists():
                continue
            prompts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": r["question"]}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for r in rows
            ]
            t0 = time.time()
            res = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=max_new, stop_token_ids=stop))
            f.write_text(
                "".join(
                    json.dumps({"id": r["id"], "completion": o.outputs[0].text}, ensure_ascii=False) + "\n"
                    for r, o in zip(rows, res, strict=True)
                ),
                encoding="utf-8",
            )
            print(f"{name} {b}: {len(rows)} in {time.time() - t0:.0f}s", flush=True)
        del llm
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

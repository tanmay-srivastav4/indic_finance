"""Run several (model, rows) generation jobs in one process, e.g. one process per Kaggle T4.

    python -m indicfin.evaluation.batch --jobs jobs.json
jobs.json: [{"model": "<adapter dir> | base", "rows": "<jsonl with question>", "out": "<jsonl>", "max_new_tokens": 400}]
Each output line: {"id", "completion"}. Greedy, same system prompt + chat template for every model (spec 10).
"""

import argparse
import gc
import json
from pathlib import Path

BASE = "CohereLabs/tiny-aya-global"


def _load(model: str):
    from unsloth import FastLanguageModel

    model_, tok = FastLanguageModel.from_pretrained(
        BASE if model == "base" else model, max_seq_length=2048, load_in_4bit=True, dtype=None
    )
    FastLanguageModel.for_inference(model_)
    return model_, tok


def main() -> None:
    import torch

    from indicfin.evaluation.generate import generate

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    jobs = json.loads(Path(ap.parse_args().jobs).read_text(encoding="utf-8"))
    for model_name in dict.fromkeys(j["model"] for j in jobs):  # load each model once
        model, tok = _load(model_name)
        for j in (j for j in jobs if j["model"] == model_name):
            rows = [json.loads(x) for x in Path(j["rows"]).read_text(encoding="utf-8").split("\n") if x]
            comps = generate(model, tok, rows, j.get("max_new_tokens", 400), batch_size=16)
            Path(j["out"]).write_text(
                "".join(
                    json.dumps({"id": r["id"], "completion": c}, ensure_ascii=False) + "\n"
                    for r, c in zip(rows, comps, strict=True)
                ),
                encoding="utf-8",
            )
            print("done", j["out"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

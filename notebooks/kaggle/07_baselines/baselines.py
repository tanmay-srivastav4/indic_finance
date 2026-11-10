# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 07: E0 baselines on dev (spec 8.7)
# Base Tiny Aya Global (4-bit, same as our adapters), **same system prompt + chat template** as every system.
# 0-shot and 3-shot (shots from the sft split, same language as the question: one T1, one T2, one unanswerable).
# Dev only; test splits run once after the model freeze.

# %% Setup
import glob, json, logging, os, subprocess, sys, time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)

import unsloth  # before transformers

root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
sys.path.insert(0, root + "/src")
logging.basicConfig(level=logging.INFO)
from huggingface_hub import login

login(os.environ["HF_TOKEN"])


def load_jsonl(name):
    return [json.loads(x) for x in open(glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0], encoding="utf-8")]


dev_rows, sft_rows = load_jsonl("dev.jsonl"), load_jsonl("sft.jsonl")

# %% Load base model (4-bit)
from unsloth import FastLanguageModel

model, tok = FastLanguageModel.from_pretrained("CohereLabs/tiny-aya-global", max_seq_length=2048, load_in_4bit=True, dtype=None)
FastLanguageModel.for_inference(model)

# %% Few-shot examples per language
SHOTS = {}
for lang in ("en", "hi", "hinglish"):
    pick = [next(r for r in sft_rows if r["language"] == lang and r["answerable"] and r["tier"] == t) for t in (1, 2)]
    pick.append(next(r for r in sft_rows if r["language"] == lang and not r["answerable"]))
    SHOTS[lang] = [(r["question"], r["solution"]) for r in pick]
print(json.dumps(SHOTS["en"], indent=1, ensure_ascii=False))

# %% Generate + score: 0-shot and 3-shot
from indicfin.evaluation.generate import generate, score
from indicfin.verifier.verify import verify

RESULTS = {}
for name in ("e0_0shot", "e0_3shot"):
    t0 = time.time()
    comps = [None] * len(dev_rows)
    for lang in ("en", "hi", "hinglish"):
        idx = [i for i, r in enumerate(dev_rows) if r["language"] == lang]
        out = generate(model, tok, [dev_rows[i] for i in idx], max_new_tokens=400, batch_size=16,
                       shots=SHOTS[lang] if name == "e0_3shot" else ())
        for i, c in zip(idx, out):
            comps[i] = c
    RESULTS[name] = score(dev_rows, comps)
    with open(f"/kaggle/working/dev_{name}.jsonl", "w", encoding="utf-8") as fh:
        for r, c in zip(dev_rows, comps):
            fh.write(json.dumps({"id": r["id"], "completion": c, "reason": verify(r, c).reason}, ensure_ascii=False) + "\n")
    print(f"\n== {name} ({time.time() - t0:.0f}s)\n" + json.dumps(RESULTS[name], indent=1))
    print("--- sample:\n" + comps[0][:600])
json.dump(RESULTS, open("/kaggle/working/e0_dev.json", "w"), indent=1)

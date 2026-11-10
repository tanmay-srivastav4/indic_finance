# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 04: SFT dev error dump + difficulty filter (spec 8.4)
# 1. Greedy dev eval of the best SFT adapter (stage 1), saving **every** completion with its verifier reason.
# 2. 8 unguided samples (temp 0.9) per rl_pool candidate -> pass counts -> GRPO curriculum pools.
# Adapter comes from the output of kernel `indicfin-03-sft` (attached as a kernel source).

# %% Settings
POOL_SIZE = 1200
SEED = 42

# %% Setup: token, install, unsloth first, package + data
import glob, json, logging, os, subprocess, sys, time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)

import unsloth  # before transformers/trl/peft

root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
sys.path.insert(0, root + "/src")
logging.basicConfig(level=logging.INFO)
from huggingface_hub import HfApi, login

login(os.environ["HF_TOKEN"])


def load_jsonl(name):
    return [json.loads(x) for x in open(glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0], encoding="utf-8")]


dev_rows, pool = load_jsonl("dev.jsonl"), load_jsonl("rl_pool.jsonl")
ADAPTER = os.path.dirname(glob.glob("/kaggle/input/**/sft_run/sft1/final/adapter_config.json", recursive=True)[0])
print(len(dev_rows), "dev rows,", len(pool), "pool rows; adapter:", ADAPTER)

# %% Where did the SFT adapter push go? (whoami + repo check; no secrets printed)
api = HfApi()
print("HF user:", api.whoami()["name"])
try:
    info = api.model_info("tanmay891/tiny-aya-indicfin-sft")
    print("repo exists; private =", info.private, "; files:", [s.rfilename for s in info.siblings])
except Exception as e:
    print("repo check failed:", type(e).__name__, str(e)[:300])

# %% Load adapter
from indicfin.training.sft import _load_adapter
from unsloth import FastLanguageModel

model, tok = _load_adapter(ADAPTER, 768)
FastLanguageModel.for_inference(model)

# %% 1. Dev dump: every completion + verifier reason
from indicfin.evaluation.generate import generate, score
from indicfin.verifier.verify import verify

OUT = "/kaggle/working"
t0 = time.time()
comps = generate(model, tok, dev_rows, max_new_tokens=400, batch_size=16)
with open(OUT + "/dev_sft1.jsonl", "w", encoding="utf-8") as fh:
    for r, c in zip(dev_rows, comps):
        v = verify(r, c)
        fh.write(json.dumps({"id": r["id"], "family": r["task_family"], "language": r["language"], "question": r["question"],
                             "gold": r["solution"], "completion": c, "reason": v.reason, "calc_ok": v.calc_ok,
                             "parsed": str(v.parsed)}, ensure_ascii=False) + "\n")
print(f"dev in {time.time() - t0:.0f}s:", json.dumps(score(dev_rows, comps), indent=1))

# %% 2. Difficulty filter: 8 samples per candidate, unguided
from indicfin.training.difficulty import candidates, histogram, sample

cands = candidates(pool, POOL_SIZE, SEED)
t0 = time.time()
counts = {}
for i in range(0, len(cands), 200):  # chunks so progress shows in the log
    counts |= sample(model, tok, cands[i : i + 200], max_new_tokens=320, batch_size=8)
    json.dump(counts, open(OUT + "/pass_counts.json", "w"), indent=0)  # partial results survive a timeout
    print(f"{len(counts)}/{len(cands)} sampled, {time.time() - t0:.0f}s, hist so far {histogram(counts)}", flush=True)
json.dump(counts, open(OUT + "/pass_counts.json", "w"), indent=0)

# %% Summary: pass-count histogram overall and by family
from collections import defaultdict

fam = defaultdict(list)
for r in cands:
    fam[r["task_family"] + ("" if r["answerable"] else "/unans")].append(counts[r["id"]])
print("overall:", histogram(counts))
for k, v in sorted(fam.items()):
    print(f"{k:22s} n={len(v):4d} mean={sum(v) / len(v) / 8:.2f} zero={sum(x == 0 for x in v)} all={sum(x == 8 for x in v)}")

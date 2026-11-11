# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 12: E3 = forgetting fix. SFT-3 -> GRPO-3 -> select + GSM8K eval, one session
# SFT-3: one stage on ALL finance tiers (incl. EMI) + 1000 GSM8K replay rows (25%; converted to our format and
# curated with CuratorKIT, verifier-gated), from base. GRPO-3: run-2 settings from SFT-3, 20% GSM8K prompts per phase.
# GPU0 trains; GPU1 evaluates SFT-3 (select + GSM8K-en/hi) while GRPO-3 runs; then both GPUs evaluate GRPO-3.

# %% Settings
SMOKE = False

# %% Setup
import gc, glob, json, logging, os, random, subprocess, sys, time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)

import unsloth  # before transformers/trl/peft

root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
sys.path.insert(0, root + "/src")
logging.basicConfig(level=logging.INFO)
from huggingface_hub import HfApi, login

login(os.environ["HF_TOKEN"])
import yaml

W = "/kaggle/working"


def load_jsonl(name):
    path = glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]
    return [json.loads(x) for x in open(path, encoding="utf-8").read().split("\n") if x]


sft_cfg = yaml.safe_load(open(root + "/configs/sft3.yaml"))
grpo_cfg = yaml.safe_load(open(root + "/configs/grpo3.yaml"))
sft_rows = load_jsonl("sft.jsonl") + load_jsonl("gsm8k_sft.jsonl")
dev_rows, select_rows = load_jsonl("dev.jsonl"), load_jsonl("select.jsonl")
phase_rows = {p: load_jsonl(f"grpo3_{p}.jsonl") for p in ("a", "b", "c")}
print(len(sft_rows), "SFT rows;", {p: len(r) for p, r in phase_rows.items()}, "GRPO prompts")

# %% Eval data (GSM8K-en / GSM8K-Hi fixed 250-item subsets, same seed as kernel 11) + background eval launcher
from datasets import load_dataset

GSM = {}
for name, repo, cfg in (("gsm8k_en", "openai/gsm8k", "main"), ("gsm8k_hi", "nvidia/GSM8K-Hi", None)):
    ds = load_dataset(repo, cfg, split="test") if cfg else load_dataset(repo, split="test")
    idx = sorted(random.Random(42).sample(range(len(ds)), 250))
    GSM[name] = [{"id": f"{name}-{i}", "question": ds[i]["question"],
                  "gold": ds[i]["answer"].split("###")[-1].lstrip("#").strip().replace(",", "")} for i in idx]
if SMOKE:
    select_rows, GSM = select_rows[:16], {k: v[:16] for k, v in GSM.items()}
for name, rows in {"select": select_rows, **GSM}.items():
    with open(f"{W}/{name}.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def launch_eval(gpu, model_dir, tag, datasets):
    jobs = [{"model": model_dir, "rows": f"{W}/{d}.jsonl", "out": f"{W}/out_{tag}_{d}.jsonl",
             "max_new_tokens": 400 if d == "select" else 512} for d in datasets]
    jf = f"{W}/jobs_{tag}_{gpu}.json"
    json.dump(jobs, open(jf, "w"))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": root + "/src"}
    return subprocess.Popen([sys.executable, "-m", "indicfin.evaluation.batch", "--jobs", jf], env=env)


# %% SFT-3 (stage 0 = everything) from base, dev eval
from indicfin.training.sft import run as sft_run

t0 = time.time()
sft_report = sft_run(sft_cfg, sft_rows, dev_rows[:16] if SMOKE else dev_rows, W + "/sft3_run",
                     max_steps=5 if SMOKE else None, stages=(0,))
json.dump(sft_report, open(W + "/sft3_report.json", "w"), indent=1, ensure_ascii=False, default=str)
SFT3 = sft_report["stage0"]["adapter"]
print(f"SFT-3 done in {time.time() - t0:.0f}s:", json.dumps(sft_report["stage0"]["dev"], indent=1))
gc.collect()
import torch

torch.cuda.empty_cache()

# %% Evaluate SFT-3 on GPU1 in the background while GRPO-3 trains on GPU0
p_sft = launch_eval(1, SFT3, "sft3", ["select", "gsm8k_en", "gsm8k_hi"])

# %% GRPO-3 phases A -> B -> C from SFT-3
from indicfin.training.grpo import run as grpo_run

t0 = time.time()
grpo_report = grpo_run(grpo_cfg, phase_rows, dev_rows[:16] if SMOKE else dev_rows, SFT3, W + "/grpo3_run",
                       max_steps=2 if SMOKE else None)
print(f"GRPO-3 done in {time.time() - t0:.0f}s")
for p, r in grpo_report.items():
    print(f"phase {p}: s/step {r['s_per_step']} dev {r['dev']['accuracy']} calc_exec {r['dev']['calc_exec_accuracy']}")
GRPO3 = grpo_report["c"]["adapter"]

# %% Evaluate GRPO-3: select on GPU0, GSM8K on GPU1 (after the SFT-3 eval finishes)
print("SFT-3 eval exit:", p_sft.wait())
procs = [launch_eval(0, GRPO3, "grpo3_c", ["select"]), launch_eval(1, GRPO3, "grpo3_c", ["gsm8k_en", "gsm8k_hi"])]
print("GRPO-3 eval exit:", [p.wait() for p in procs])

# %% Score
from decimal import Decimal

from indicfin.evaluation.generate import score
from indicfin.verifier.normalize import parse_answer
from indicfin.verifier.verify import verify


def outs(tag, d):
    f = f"{W}/out_{tag}_{d}.jsonl"
    return [json.loads(x)["completion"] for x in open(f, encoding="utf-8").read().split("\n") if x] if os.path.exists(f) else None


RESULTS = {}
for tag in ("sft3", "grpo3_c"):
    c = outs(tag, "select")
    RESULTS[tag] = {"select": score(select_rows, c) if c else None}
    for d, rows in GSM.items():
        c = outs(tag, d)
        if not c:
            continue
        res = []
        for r, comp in zip(rows, c):
            g = parse_answer(r["gold"])
            if isinstance(g, Decimal):
                rec = {"answerable": True, "target": {"value": str(g), "tol_abs": "0.01", "tol_rel": "0"}, "question_numbers": []}
                res.append(verify(rec, comp))
        RESULTS[tag][d] = {"n": len(res), "accuracy": round(sum(v.correct for v in res) / len(res), 4),
                           "insufficient": sum(v.reason == "false_abstain" for v in res)}
json.dump(RESULTS, open(W + "/e3_results.json", "w"), indent=1, default=str)
for tag, r in RESULTS.items():
    s = r["select"] or {}
    print(f"{tag}: select acc {s.get('accuracy')} calc_exec {s.get('calc_exec_accuracy')} abst {s.get('abstain_recall')} "
          f"false {s.get('false_abstain')} | gsm8k_en {r.get('gsm8k_en')} | gsm8k_hi {r.get('gsm8k_hi')}")
print("baseline (kernel 11): base gsm8k en .696 / hi .562 · GRPO2 C select .431, gsm8k en .568 / hi .450")

# %% Push adapters (full run only); drop checkpoints
import shutil

if not SMOKE:
    api = HfApi()
    for cfg, adapter, msg in ((sft_cfg, SFT3, f"E3 SFT-3 dev acc {sft_report['stage0']['dev']['accuracy']}"),
                              (grpo_cfg, GRPO3, f"E3 GRPO-3 phase C dev acc {grpo_report['c']['dev']['accuracy']}")):
        api.create_repo(cfg["hf_repo"], private=False, exist_ok=True)
        api.upload_folder(folder_path=adapter, repo_id=cfg["hf_repo"], commit_message=msg)
        print("pushed", cfg["hf_repo"])
for d in glob.glob(W + "/**/checkpoint-*", recursive=True):
    shutil.rmtree(d, ignore_errors=True)

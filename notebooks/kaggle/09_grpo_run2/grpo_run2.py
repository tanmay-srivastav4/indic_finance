# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 09: VeRC-GRPO run 2 (E2-run2)
# Changes vs run 1: 8 generations/prompt, phase C 120 steps, `calc_correct_reward` (0.2), EMI/CI/disc_succ
# boosted in the phase sets. Config `configs/grpo2.yaml`, data `grpo2_{a,b,c}.jsonl`.
# Starts from the best SFT adapter (stage 1, kernel `indicfin-03-sft` output). Phase prompt sets
# `grpo_{a,b,c}.jsonl` were built locally from the difficulty-filtered rl_pool (spec 8.4-8.5).
# Logic lives in `indicfin.training.grpo`. `SMOKE = True`: 2 steps per phase, 16 dev rows.

# %% Settings
SMOKE = False

# %% Setup: token, install, unsloth first, package + data
import glob, json, logging, os, subprocess, sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)

import unsloth  # before transformers/trl/peft

root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
sys.path.insert(0, root + "/src")
logging.basicConfig(level=logging.INFO)
from huggingface_hub import login

login(os.environ["HF_TOKEN"])
import yaml


def load_jsonl(name):
    return [json.loads(x) for x in open(glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0], encoding="utf-8")]


cfg = yaml.safe_load(open(root + "/configs/grpo2.yaml"))
phase_rows = {p: load_jsonl(f"grpo2_{p}.jsonl") for p in ("a", "b", "c")}
dev_rows = load_jsonl("dev.jsonl")
ADAPTER = os.path.dirname(glob.glob("/kaggle/input/**/sft_run/sft1/final/adapter_config.json", recursive=True)[0])
print({p: len(r) for p, r in phase_rows.items()}, "prompts;", len(dev_rows), "dev; adapter:", ADAPTER)

# %% Train A -> B -> C (+ dev eval after each phase)
from indicfin.training.grpo import run

OUT = "/kaggle/working/grpo_run"
os.makedirs(OUT, exist_ok=True)
report = run(cfg, phase_rows, dev_rows[:16] if SMOKE else dev_rows, ADAPTER, OUT, max_steps=2 if SMOKE else None)

# %% Report: per phase speed, dev metrics, reward curves
for p, r in report.items():
    print(f"\n== phase {p}: prompts={r['prompts']} steps={r['steps']} s/step={r['s_per_step']} peak={r['peak_gb']}GB")
    print(json.dumps(r["dev"], indent=1))
    for h in r["log_history"]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()
               if any(s in k for s in ("reward", "loss", "grad_norm", "clip", "step", "kl", "length"))})

# %% Push final adapter to HF (full run only), drop checkpoints
import shutil

if cfg.get("hf_repo") and not SMOKE:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(cfg["hf_repo"], private=False, exist_ok=True)
    last = list(report)[-1]
    api.upload_folder(folder_path=report[last]["adapter"], repo_id=cfg["hf_repo"],
                      commit_message=f"VeRC-GRPO phase {last} dev acc {report[last]['dev']['accuracy']}")
    print("pushed", cfg["hf_repo"], api.model_info(cfg["hf_repo"]).sha)
for d in glob.glob(OUT + "/grpo_*/checkpoint-*"):
    shutil.rmtree(d, ignore_errors=True)

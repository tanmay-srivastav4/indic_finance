# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 22: E4 = VeRC-GRPO from the BASE model (no SFT)
# Guided prefixes replace the SFT cold start; KL anchor to base (beta 0.04); 30% general-maths prompts (GSM8K en +
# GSM8K-Hindi) rewarded on correctness/format/language only; 512-token completions. Config `configs/grpo4.yaml`,
# data `grpo4_{a,b,c}.jsonl`. `SMOKE = True`: 2 steps per phase, 16 dev rows. Adapter -> tanmay891/tiny-aya-indicfin-grpo-e4.

# %% Settings
SMOKE = False

# %% Setup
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
import yaml


def load_jsonl(name):
    path = glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]
    return [json.loads(x) for x in open(path, encoding="utf-8").read().split("\n") if x]


cfg = yaml.safe_load(open(root + "/configs/grpo4.yaml"))
phase_rows = {p: load_jsonl(f"grpo4_{p}.jsonl") for p in ("a", "b", "c")}
dev_rows = load_jsonl("dev.jsonl")
print({p: len(r) for p, r in phase_rows.items()}, "prompts;", len(dev_rows), "dev")

# %% GRPO from base: phases A -> B -> C (+ dev eval after each phase)
from indicfin.training.grpo import run

OUT = "/kaggle/working/grpo4_run"
t0 = time.time()
report = run(cfg, phase_rows, dev_rows[:16] if SMOKE else dev_rows, None, OUT, max_steps=2 if SMOKE else None)
print(f"done in {time.time() - t0:.0f}s")

# %% Report: speed, KL, rewards, dev metrics per phase
for p, r in report.items():
    d = r["dev"]
    print(f"\n== phase {p}: steps={r['steps']} s/step={r['s_per_step']} peak={r['peak_gb']}GB | dev acc {d['accuracy']} "
          f"calc_exec {d.get('calc_exec_accuracy')} abstain {d['abstain_recall']} false {d['false_abstain']} fmt {d['format_valid']}")
    hist = [h for h in r["log_history"] if "reward" in h]
    for h in hist[:: max(1, len(hist) // 8)] + hist[-1:]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()
               if k in ("step", "reward", "kl", "frac_reward_zero_std", "completions/mean_length", "completions/clipped_ratio")
               or k.endswith("correctness_reward/mean")})

# %% Push final adapter (full run only); drop checkpoints
import shutil

if not SMOKE:
    api = HfApi()
    api.create_repo(cfg["hf_repo"], private=False, exist_ok=True)
    api.upload_folder(folder_path=report["c"]["adapter"], repo_id=cfg["hf_repo"],
                      commit_message=f"E4 GRPO-from-base phase C dev acc {report['c']['dev']['accuracy']}")
    print("pushed", cfg["hf_repo"])
for d in glob.glob(OUT + "/**/checkpoint-*", recursive=True):
    shutil.rmtree(d, ignore_errors=True)

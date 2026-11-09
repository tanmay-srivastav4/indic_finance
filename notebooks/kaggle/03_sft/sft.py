# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 03: curriculum SFT (E1)
# SFT-1 (T1+T2) -> SFT-2 (T3 x2 + 30% replay), completion-only loss, dev verifier accuracy after each stage.
# Logic lives in `indicfin.training.sft`; this notebook only sets up and calls it.
# `SMOKE = True` runs 5 steps per stage on 16 dev rows (spec: smoke-test every config before a full run).

# %% Settings
SMOKE = False

# %% Setup: token, install, unsloth first, package + data
import glob, json, logging, os, subprocess, sys, tarfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)

import unsloth  # before transformers/trl/peft

tars = glob.glob("/kaggle/input/**/indicfin_src.tar.gz", recursive=True)
if tars:
    tarfile.open(tars[0]).extractall("/kaggle/working/indicfin")
    root = "/kaggle/working/indicfin"
else:
    root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
sys.path.insert(0, root + "/src")
logging.basicConfig(level=logging.INFO)
from huggingface_hub import login

login(os.environ["HF_TOKEN"])

import yaml


def load_jsonl(name):
    return [json.loads(x) for x in open(glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0], encoding="utf-8")]


cfg = yaml.safe_load(open(root + "/configs/sft.yaml"))
sft_rows, dev_rows = load_jsonl("sft.jsonl"), load_jsonl("dev.jsonl")
print(len(sft_rows), "sft rows,", len(dev_rows), "dev rows; config:", cfg)

# %% Train SFT-1 -> SFT-2 (+ dev eval after each stage)
from indicfin.training.sft import run

OUT = "/kaggle/working/sft_run"
os.makedirs(OUT, exist_ok=True)
report = run(cfg, sft_rows, dev_rows[:16] if SMOKE else dev_rows, OUT, max_steps=5 if SMOKE else None)

# %% Report
json.dump(report, open(OUT + "/report.json", "w"), indent=1, ensure_ascii=False, default=str)
for stage in ("stage1", "stage2"):
    r = report[stage]
    print(f"\n== {stage}: rows={r['rows']} steps={r['steps']} loss={r['final_loss']} train_s={r['train_s']}")
    print(json.dumps(r["dev"], indent=1))
    print("--- sample dev completion:\n" + r["dev_samples"][0])
print("\nBEST:", report["best"])

# %% Push best adapter to HF (only when configured), then drop checkpoints to keep /kaggle/working small
import shutil

if cfg.get("hf_repo") and not SMOKE:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(cfg["hf_repo"], private=False, exist_ok=True)
    api.upload_folder(folder_path=report[report["best"]]["adapter"], repo_id=cfg["hf_repo"],
                      commit_message=f"SFT {report['best']} dev acc {report[report['best']]['dev']['accuracy']}")
for d in glob.glob(OUT + "/sft*/checkpoint-*"):
    shutil.rmtree(d, ignore_errors=True)

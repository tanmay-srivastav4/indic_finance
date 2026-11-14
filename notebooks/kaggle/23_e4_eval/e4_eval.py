# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 23: evaluate E4 (GRPO from base) vs our current final (run 3) vs base, vLLM on 2x T4
# Finance: IndicFin select + dev (our verifier), FinQA, ConvFinQA, BhashaBench-Finance en/hi.
# Indian-language maths: GSM8K-Indic hi + hi_roman. General maths for E4: GSM8K, MGSM (run 3 has these already).
# Same prompts, greedy decoding. Adapters merged into fp16 copies in /kaggle/working for inference only (never published).

# %%
import gc, glob, json, os, subprocess, sys, time

os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # peft rejects Kaggle's torchao
root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
from huggingface_hub import login

login(os.environ["HF_TOKEN"])

# %% merge both adapters (inference copies only)
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "CohereLabs/tiny-aya-global"


def adapter(kernel, sub, hf_repo):
    """Kernel output if attached (a saved run), else the adapter the run pushed to HF (an interactive run)."""
    hits = glob.glob(f"/kaggle/input/**/{kernel}/**/{sub}/final/adapter_config.json", recursive=True)
    return os.path.dirname(hits[0]) if hits else hf_repo


for name, path in (("e4", adapter("indicfin-22-e4", "grpo_c", "tanmay891/tiny-aya-indicfin-grpo-e4")),
                   ("run3", adapter("indicfin-12-e3", "grpo_c", "tanmay891/tiny-aya-indicfin-grpo-run3"))):
    m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    PeftModel.from_pretrained(m, path).merge_and_unload().save_pretrained(f"/kaggle/working/merged_{name}")
    AutoTokenizer.from_pretrained(BASE).save_pretrained(f"/kaggle/working/merged_{name}")
    del m
    gc.collect()
    print("merged", name, path)

# %% generate: GPU0 = E4 on everything; GPU1 = base, then run 3, on everything except GSM8K/MGSM (run 3 has them)
DEV = glob.glob("/kaggle/input/**/dev.jsonl", recursive=True)[0]
FIN = ["IndicFin select", "IndicFin dev", "FinQA", "ConvFinQA", "BhashaBench-Finance (en)", "BhashaBench-Finance (hi)",
       "GSM8K-Indic (hi)", "GSM8K-Indic (hi_roman)"]
JOBS = {0: [("e4", "/kaggle/working/merged_e4", FIN + ["GSM8K", "MGSM (10 langs)"])],
        1: [("base", BASE, FIN), ("run3", "/kaggle/working/merged_run3", FIN)]}


def gpu_worker(g, jobs):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": root + "/src"}
    cmds = [[sys.executable, "-m", "indicfin.evaluation.bench_run", "--models", f"{n}={p}", "--out",
             "/kaggle/working/e4eval", "--indicfin_dev", DEV, "--max_model_len", "4096", "--benchmarks", *b]
            for n, p, b in jobs]
    # one process per model (vLLM frees GPU memory reliably only at process exit), run in sequence on this GPU
    return subprocess.Popen(" && ".join(" ".join(f"'{c}'" for c in cmd) for cmd in cmds), shell=True, env=env)


t0 = time.time()
procs = [gpu_worker(g, j) for g, j in JOBS.items()]
print("exit codes:", [p.wait() for p in procs], f"{time.time() - t0:.0f}s")
print(sorted(os.listdir("/kaggle/working/e4eval")))

# %% pack results for download (works in an interactive session too), drop merged weights
import shutil

shutil.make_archive("/kaggle/working/e4eval_results", "zip", "/kaggle/working/e4eval")
for name in ("e4", "run3"):
    shutil.rmtree(f"/kaggle/working/merged_{name}", ignore_errors=True)

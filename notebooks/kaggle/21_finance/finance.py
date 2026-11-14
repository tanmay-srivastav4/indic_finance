# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 21: finance benchmarks, base vs FINAL model (GRPO-3 phase C), vLLM, base on GPU0, ours on GPU1
# FinQA (test), ConvFinQA (FLARE test), BhashaBench-Finance quantitative MCQs (2,007 en + 1,003 hi).
# Same setup as the teammate's table: greedy, one shared prompt ("Solve the problem step by step. End with the final
# answer in \boxed{}."), full test sets; IndicFin dev uses the project system prompt. Adapter merged into an fp16
# copy in /kaggle/working for inference only (never published). Scoring is done offline (Math-Verify / our verifier).

# %%
import glob, json, os, subprocess, sys, time

os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # peft rejects Kaggle's torchao
root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
from huggingface_hub import login

login(os.environ["HF_TOKEN"])

# %% merge final adapter (inference copy only)
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "CohereLabs/tiny-aya-global"
ADP = os.path.dirname(glob.glob("/kaggle/input/**/indicfin-12-e3/**/grpo_c/final/adapter_config.json", recursive=True)[0])
m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, low_cpu_mem_usage=True)
PeftModel.from_pretrained(m, ADP).merge_and_unload().save_pretrained("/kaggle/working/merged_grpo3")
AutoTokenizer.from_pretrained(BASE).save_pretrained("/kaggle/working/merged_grpo3")
del m

# %% generate: base on GPU0, our model on GPU1, same benchmarks and prompts
BENCH = ["FinQA", "ConvFinQA", "BhashaBench-Finance (en)", "BhashaBench-Finance (hi)"]
procs, t0 = [], time.time()
for g, model in ((0, "base=" + BASE), (1, "grpo=/kaggle/working/merged_grpo3")):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": root + "/src"}
    procs.append(subprocess.Popen([sys.executable, "-m", "indicfin.evaluation.bench_run", "--models", model,
                                   "--out", "/kaggle/working/fin", "--max_model_len", "4096", "--benchmarks", *BENCH], env=env))
print("exit codes:", [p.wait() for p in procs], f"{time.time() - t0:.0f}s")
print(sorted(os.listdir("/kaggle/working/fin")))

# %% drop the merged weights so they are not part of the kernel output
import shutil

shutil.rmtree("/kaggle/working/merged_grpo3", ignore_errors=True)

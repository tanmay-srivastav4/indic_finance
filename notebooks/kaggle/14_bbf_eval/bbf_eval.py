# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 14: BhashaBench-Finance external eval (500 real exam quant MCQs, en + hi): base, SFT, GRPO run 2 C
# Same system prompt for every model, greedy, both T4s. Scored by `indicfin.evaluation.external.score_mcq`.

# %%
import glob, json, os, subprocess, sys, time

os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)
root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
sys.path.insert(0, root + "/src")
W = "/kaggle/working"
rows_path = glob.glob("/kaggle/input/**/bbf_eval.jsonl", recursive=True)[0]


def adapter(kernel, sub):
    return os.path.dirname(glob.glob(f"/kaggle/input/**/{kernel}/**/{sub}/final/adapter_config.json", recursive=True)[0])


MODELS = {"base": "base", "sft": adapter("indicfin-03-sft", "sft1"), "grpo2_c": adapter("indicfin-09-grpo-run2", "grpo_c")}
gpu = {0: ["base"], 1: ["sft", "grpo2_c"]}
procs, t0 = [], time.time()
for g, ms in gpu.items():
    jobs = [{"model": MODELS[m], "rows": rows_path, "out": f"{W}/out_{m}_bbf.jsonl", "max_new_tokens": 512} for m in ms]
    json.dump(jobs, open(f"{W}/jobs{g}.json", "w"))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": root + "/src"}
    procs.append(subprocess.Popen([sys.executable, "-m", "indicfin.evaluation.batch", "--jobs", f"{W}/jobs{g}.json"], env=env))
print("exit codes:", [p.wait() for p in procs], f"{time.time() - t0:.0f}s")

# %%
from indicfin.evaluation.external import score_mcq

rows = [json.loads(x) for x in open(rows_path, encoding="utf-8").read().split("\n") if x]
RES = {}
for m in MODELS:
    f = f"{W}/out_{m}_bbf.jsonl"
    if os.path.exists(f):
        comps = [json.loads(x)["completion"] for x in open(f, encoding="utf-8").read().split("\n") if x]
        RES[m] = score_mcq(rows, comps)
        print(m, RES[m])
json.dump(RES, open(f"{W}/bbf_results.json", "w"), indent=1)

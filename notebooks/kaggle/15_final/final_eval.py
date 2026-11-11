# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 15: FINAL evaluation (run once, after the freeze: final = GRPO-3 phase C)
# Test splits (frozen 7 Nov, never used before): test_infamily 450, test_heldout 150, test_abstain 102.
# Systems: base (E0, same system prompt), SFT (E1), RFT (E2b), GRPO run 2 C (E2), SFT-3, GRPO-3 C (final).
# Also: BhashaBench external set for SFT-3 / GRPO-3, and demo presets (base + final). Generation only; scoring is
# done with the AuditKIT harness on the saved outputs. Greedy, both T4s.

# %%
import glob, json, os, subprocess, sys, time

os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)
root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
W = "/kaggle/working"


def adapter(kernel, sub):
    return os.path.dirname(glob.glob(f"/kaggle/input/**/{kernel}/**/{sub}/final/adapter_config.json", recursive=True)[0])


def data(name):
    return glob.glob(f"/kaggle/input/**/{name}.jsonl", recursive=True)[0]


MODELS = {
    "base": "base",
    "sft": adapter("indicfin-03-sft", "sft1"),
    "rft": adapter("indicfin-06-rft", "sft0"),
    "grpo2_c": adapter("indicfin-09-grpo-run2", "grpo_c"),
    "sft3": adapter("indicfin-12-e3", "sft0"),
    "grpo3_c": adapter("indicfin-12-e3", "grpo_c"),
}
print(json.dumps(MODELS, indent=1))
TESTS = ["test_infamily", "test_heldout", "test_abstain"]


def job(m, d, tokens=400):
    return {"model": MODELS[m], "rows": data(d), "out": f"{W}/out_{m}_{d}.jsonl", "max_new_tokens": tokens}


gpu = {
    0: [job(m, d) for m in ("base", "sft", "rft") for d in TESTS] + [job("base", "presets_eval"), job("sft3", "bbf_eval", 512)],
    1: [job(m, d) for m in ("grpo2_c", "sft3", "grpo3_c") for d in TESTS] + [job("grpo3_c", "presets_eval"), job("grpo3_c", "bbf_eval", 512)],
}
procs, t0 = [], time.time()
for g, js in gpu.items():
    json.dump(js, open(f"{W}/jobs{g}.json", "w"))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": root + "/src"}
    procs.append(subprocess.Popen([sys.executable, "-m", "indicfin.evaluation.batch", "--jobs", f"{W}/jobs{g}.json"], env=env))
print("exit codes:", [p.wait() for p in procs], f"{time.time() - t0:.0f}s")
print(sorted(os.path.basename(f) for f in glob.glob(W + "/out_*.jsonl")))

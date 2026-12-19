# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 11: model selection on `select` (450 fresh questions) + GSM8K-en / GSM8K-Hi regression check
# Candidates: SFT stage 1, GRPO run 1 (after C), GRPO run 2 (after A, after C). Base added for GSM8K.
# Greedy, same system prompt for every model; both T4s, one process each. Test splits are NOT touched.

# %% Setup
import glob, json, os, random, subprocess, sys, time

os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)
root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
sys.path.insert(0, root + "/src")
W = "/kaggle/working"


def adapter(kernel, sub):
    return os.path.dirname(glob.glob(f"/kaggle/input/**/{kernel}/**/{sub}/final/adapter_config.json", recursive=True)[0])


MODELS = {
    "sft": adapter("indicfin-03-sft", "sft1"),
    "grpo1_c": adapter("indicfin-05-grpo", "grpo_c"),
    "grpo2_a": adapter("indicfin-09-grpo-run2", "grpo_a"),
    "grpo2_c": adapter("indicfin-09-grpo-run2", "grpo_c"),
    "base": "base",
}
print(json.dumps(MODELS, indent=1))

# %% Data: select split + fixed 250-item GSM8K-en / GSM8K-Hi subsets (seed 42)
from datasets import load_dataset

select_rows = [json.loads(x) for x in open(glob.glob("/kaggle/input/**/select.jsonl", recursive=True)[0], encoding="utf-8")]
GSM = {}
for name, repo, cfg in (("gsm8k_en", "openai/gsm8k", "main"), ("gsm8k_hi", "nvidia/GSM8K-Hi", None)):
    ds = load_dataset(repo, cfg, split="test") if cfg else load_dataset(repo, split="test")
    idx = sorted(random.Random(42).sample(range(len(ds)), 250))
    GSM[name] = [{"id": f"{name}-{i}", "question": ds[i]["question"],
                  "gold": ds[i]["answer"].split("###")[-1].lstrip("#").strip().replace(",", "")} for i in idx]  # 1 GSM8K-Hi item uses ###
for name, rows in {"select": select_rows, **GSM}.items():
    with open(f"{W}/{name}.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print(len(select_rows), "select;", {k: len(v) for k, v in GSM.items()}, "gsm")


# %% Jobs, balanced over the 2 GPUs, then run
def job(m, data, tokens):
    return {"model": MODELS[m], "rows": f"{W}/{data}.jsonl", "out": f"{W}/out_{m}_{data}.jsonl", "max_new_tokens": tokens}


gpu = {
    0: [job(m, "select", 400) for m in ("sft", "grpo1_c", "grpo2_a", "grpo2_c")]
    + [job("grpo2_c", d, 512) for d in GSM],
    1: [job(m, d, 512) for m in ("base", "sft", "grpo1_c", "grpo2_a") for d in GSM],
}
procs, t0 = [], time.time()
for g, js in gpu.items():
    json.dump(js, open(f"{W}/jobs{g}.json", "w"))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": root + "/src"}
    procs.append(subprocess.Popen([sys.executable, "-m", "indicfin.evaluation.batch", "--jobs", f"{W}/jobs{g}.json"], env=env))
print("exit codes:", [p.wait() for p in procs], f"{time.time() - t0:.0f}s")

# %% Score: select (our verifier, all metrics) and GSM8K (final number, exact)
from indicfin.evaluation.generate import score
from indicfin.verifier.verify import verify


def load_out(m, data):
    f = f"{W}/out_{m}_{data}.jsonl"
    return [json.loads(x)["completion"] for x in open(f, encoding="utf-8")] if os.path.exists(f) else None


RESULTS = {"select": {}, "gsm8k_en": {}, "gsm8k_hi": {}}
for m in MODELS:
    comps = load_out(m, "select")
    if comps:
        RESULTS["select"][m] = score(select_rows, comps)
    for d, rows in GSM.items():
        comps = load_out(m, d)
        if comps:
            recs = [{"answerable": True, "target": {"value": r["gold"], "tol_abs": "0.01", "tol_rel": "0"},
                     "question_numbers": []} for r in rows]
            res = [verify(rec, c) for rec, c in zip(recs, comps)]
            RESULTS[d][m] = {"accuracy": round(sum(v.correct for v in res) / len(res), 4),
                             "format_valid": round(sum(v.valid_format for v in res) / len(res), 4),
                             "insufficient": sum(v.reason == "false_abstain" for v in res)}
json.dump(RESULTS, open(f"{W}/select_gsm_results.json", "w"), indent=1)
for m, s in RESULTS["select"].items():
    print(f"select {m:8s} acc {s['accuracy']} calc_exec {s['calc_exec_accuracy']} abst {s['abstain_recall']} "
          f"false {s['false_abstain']} lang {s['by_language']}")
for d in GSM:
    for m, s in RESULTS[d].items():
        print(f"{d} {m:8s} {s}")

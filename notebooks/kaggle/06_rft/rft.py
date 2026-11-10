# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 06: RFT (E2b, spec 8.6)
# Sample the SFT stage-1 adapter (8x unguided pool, 4x G1 prompts for 0/8 problems) on **both T4s** (one process each),
# keep verifier-passing samples, dedupe, then SFT 1 epoch from the SFT adapter (lr 5e-5) and score dev.
# Needs kernel outputs: `indicfin-03-sft` (adapter) and `indicfin-04-difficulty` (pass_counts.json).

# %% Settings
SMOKE = False

# %% Setup
import glob, json, logging, os, subprocess, sys, time

os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)
root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
sys.path.insert(0, root + "/src")
logging.basicConfig(level=logging.INFO)
import yaml


def load_jsonl(name):
    return [json.loads(x) for x in open(glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0], encoding="utf-8")]


cfg = yaml.safe_load(open(root + "/configs/rft.yaml"))
pool, dev_rows = load_jsonl("rl_pool.jsonl"), load_jsonl("dev.jsonl")
counts = json.load(open(glob.glob("/kaggle/input/**/pass_counts.json", recursive=True)[0]))
ADAPTER = os.path.dirname(glob.glob("/kaggle/input/**/sft_run/sft1/final/adapter_config.json", recursive=True)[0])

# %% Sampling jobs, split across the 2 GPUs
from indicfin.training.rft import jobs

js = jobs(pool, counts, cfg["sample"]["n_unguided"], cfg["sample"]["n_guided"])
if SMOKE:
    js = js[:16]
print(len(js), "jobs:", sum(j["prefix"] == "" for j in js), "unguided,", sum(j["prefix"] != "" for j in js), "guided")
# unguided 8x samples already drawn by the difficulty filter (same model, same settings): reuse them
prev = {d["id"]: d for f in glob.glob("/kaggle/input/**/samples[01].jsonl", recursive=True)
        for d in map(json.loads, open(f, encoding="utf-8"))}
todo = [j for j in js if not (j["prefix"] == "" and j["id"] in prev)]
print(len(js) - len(todo), "jobs reused from the filter;", len(todo), "to sample")
W = "/kaggle/working"
procs = []
t0 = time.time()
for g in (0, 1):
    with open(f"{W}/jobs{g}.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in js[g::2])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": root + "/src"}
    procs.append(subprocess.Popen([sys.executable, "-m", "indicfin.training.rft", "sample", "--adapter", ADAPTER,
                                   "--jobs", f"{W}/jobs{g}.jsonl", "--out", f"{W}/samples{g}.jsonl",
                                   "--max_new_tokens", str(cfg["sample"]["max_new_tokens"])], env=env))
print("exit codes:", [p.wait() for p in procs], f"{time.time() - t0:.0f}s")

# %% Verifier gate + dedupe
from indicfin.training.rft import select

by_id = {j["id"]: j for j in js}
done = [json.loads(x) for g in (0, 1) for x in open(f"{W}/samples{g}.jsonl", encoding="utf-8")]
done += [prev[j["id"]] for j in js if j not in todo]
order = [by_id[d["id"]] for d in done]
rft_rows = select(order, [d["completions"] for d in done])
n_samples = sum(len(d["completions"]) for d in done)
print(f"{len(done)}/{len(js)} jobs sampled, {n_samples} samples -> {len(rft_rows)} accepted rows "
      f"({len({r['id'] for r in rft_rows})} problems)")
with open(f"{W}/rft_rows.jsonl", "w", encoding="utf-8") as fh:
    fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rft_rows)

# %% SFT 1 epoch from the SFT adapter
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import unsloth  # noqa: F401  (first import of unsloth in this process)
from huggingface_hub import login

login(os.environ["HF_TOKEN"])
from indicfin.training.sft import run

OUT = W + "/rft_run"
os.makedirs(OUT, exist_ok=True)
report = run(cfg, rft_rows, dev_rows[:16] if SMOKE else dev_rows, OUT, max_steps=5 if SMOKE else None, stages=(0,),
             resume_from=ADAPTER)
report["sampling"] = {"jobs": len(js), "sampled": len(done), "samples": n_samples, "accepted": len(rft_rows)}
json.dump(report, open(OUT + "/report.json", "w"), indent=1, ensure_ascii=False, default=str)
print(json.dumps(report["stage0"]["dev"], indent=1))

# %% Push adapter (full run only), drop checkpoints
import shutil

if cfg.get("hf_repo") and not SMOKE:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(cfg["hf_repo"], private=False, exist_ok=True)
    api.upload_folder(folder_path=report["stage0"]["adapter"], repo_id=cfg["hf_repo"],
                      commit_message=f"RFT dev acc {report['stage0']['dev']['accuracy']}")
for d in glob.glob(OUT + "/sft*/checkpoint-*"):
    shutil.rmtree(d, ignore_errors=True)

# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 02: GRPO smoke test (go/no-go part 3)
# AlignTune GRPO (Unsloth backend) for **10 steps** on Tiny Aya Global with our 5 verifier-based rewards,
# using **phase C settings** (mostly unguided, max 320 completion tokens), the slowest phase, for the s/step gate:
# <= 3 min/step proceed; > 3 min use the smaller settings; > 4 min or repeated NaNs -> RFT is the main result.
# Source of truth: `notebooks/kaggle/02_grpo_smoke/grpo_smoke.py` (jupytext percent format).

# %% Setup: token, install, unsloth first, package + data
import glob, json, os, subprocess, sys, tarfile, time, traceback

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)

import unsloth  # before transformers/trl/peft

tars = glob.glob("/kaggle/input/**/indicfin_src.tar.gz", recursive=True)
if tars:
    tarfile.open(tars[0]).extractall("/kaggle/working/indicfin")
    sys.path.insert(0, "/kaggle/working/indicfin/src")
else:
    pkg = glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)
    sys.path.insert(0, os.path.dirname(os.path.dirname(pkg[0])))
from huggingface_hub import login

login(os.environ["HF_TOKEN"])
src_rows = [json.loads(x) for x in open(glob.glob("/kaggle/input/**/grpo_smoke.jsonl", recursive=True)[0], encoding="utf-8")]
print(len(src_rows), "prompts;", sum(r["guidance"] > 0 for r in src_rows), "guided")

# %% Build plain-string prompts: chat template (system + user) + guided prefix inside the assistant turn
from transformers import AutoTokenizer

from indicfin.training.curriculum import prompt_text

MODEL = "CohereLabs/tiny-aya-global"
tok = AutoTokenizer.from_pretrained(MODEL)
prompts_path = "/kaggle/working/grpo_smoke_prompts.jsonl"
with open(prompts_path, "w", encoding="utf-8") as fh:
    for r in src_rows:
        row = {k: v for k, v in r.items() if k not in ("messages", "prefix")}  # keep reward columns only
        row["prompt"] = prompt_text(r, tok)
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
guided = next(r for r in src_rows if r["guidance"] > 0)
print("EXAMPLE GUIDED PROMPT:\n" + prompt_text(guided, tok))

# %% Rewards: our verifier-based callables, instrumented to prove AlignTune calls them with the right columns
from indicfin.rewards import aligntune_reward_specs

WEIGHTS = {"correctness_reward": 1.0, "format_reward": 0.1, "calc_reward": 0.1, "process_reward": 0.15, "language_reward": 0.1}
CALLS = {}
specs = aligntune_reward_specs(WEIGHTS)
for s in specs:
    inner = s["params"]["function"]

    def logged(completion, _inner=inner, **row):
        c = CALLS.setdefault(_inner.__name__, {"n": 0, "sum": 0.0, "keys": sorted(row)})
        v = _inner(completion, **row)
        c["n"] += 1
        c["sum"] += v
        return v

    logged.__name__ = inner.__name__
    s["params"]["function"] = logged

# %% Patch: print the effective GRPOConfig so we know AlignTune passed our settings through
from aligntune.backends.unsloth.rl.grpo.grpo import UnslothGRPOTrainer

EFFECTIVE = {}
_orig = UnslothGRPOTrainer.setup_trainer


def _setup_and_report(self, *a, **k):
    r = _orig(self, *a, **k)
    args = self.trainer.args
    for f in ["max_completion_length", "num_generations", "per_device_train_batch_size", "gradient_accumulation_steps",
              "generation_batch_size", "learning_rate", "beta", "epsilon", "epsilon_high", "loss_type", "scale_rewards",
              "mask_truncated_completions", "temperature", "top_p", "fp16", "bf16", "max_grad_norm", "reward_weights"]:
        EFFECTIVE[f] = getattr(args, f, "n/a")
    print("EFFECTIVE GRPOConfig:", json.dumps(EFFECTIVE, indent=1, default=str))
    return r


UnslothGRPOTrainer.setup_trainer = _setup_and_report

# %% Train 10 steps
import aligntune
import torch

RESULT = {}
try:
    torch.cuda.reset_peak_memory_stats()
    trainer = aligntune.create_rl_trainer(
        model_name=MODEL, dataset_name=prompts_path, algorithm="grpo", backend="unsloth",
        output_dir="/kaggle/working/grpo_smoke", max_steps=10, num_epochs=1,
        batch_size=4, gradient_accumulation_steps=4, num_generations=4,
        learning_rate=5e-6, max_seq_length=800, max_completion_length=320,
        beta=0.04, epsilon=0.2, epsilon_high=0.28, loss_type="grpo", scale_rewards="group",
        mask_truncated_completions=True, temperature=0.9, top_p=1.0,
        use_peft=True, lora_r=32, lora_alpha=64, lora_dropout=0.05,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        quantization={"load_in_4bit": True}, precision="fp16", seed=42, logging_steps=1, save_interval=1000,
        rewards=specs,
    )
    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0
    hist = trainer.trainer.state.log_history
    RESULT = {"ok": True, "train_s": round(train_s), "s_per_step": round(train_s / 10, 1),
              "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "log_history": hist}
except Exception as e:
    traceback.print_exc()
    RESULT = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:2000]}"}

# %% Summary: s/step gate, reward calls, per-step metrics
RESULT["effective_config"] = EFFECTIVE
RESULT["reward_calls"] = {k: {"n": v["n"], "mean": round(v["sum"] / max(v["n"], 1), 3), "keys": v["keys"]} for k, v in CALLS.items()}
if RESULT.get("ok"):
    spm = RESULT["s_per_step"] / 60
    RESULT["gate"] = "proceed" if spm <= 3 else ("smaller settings" if spm <= 4 else "RFT main")
json.dump(RESULT, open("/kaggle/working/grpo_smoke.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in RESULT.items() if k != "log_history"}, indent=1, default=str))
for h in RESULT.get("log_history", []):
    print({k: h[k] for k in h if any(s in k for s in ("reward", "loss", "grad_norm", "completion", "clip", "step", "kl"))})

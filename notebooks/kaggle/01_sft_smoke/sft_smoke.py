# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 01: SFT smoke test (go/no-go part 2)
# AlignTune SFT (Unsloth backend), 20 steps, QLoRA 4-bit + fp16 on one T4, 50 English rows.
# This version enforces **completion-only loss** (spec 8.3) and proves it by decoding the trained-on tokens.
# Source of truth: `notebooks/kaggle/01_sft_smoke/sft_smoke.py` (jupytext percent format).

# %% Setup: token, install, unsloth first, package + data
import glob, inspect, json, os, subprocess, sys, tarfile, time, traceback

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
tok_files = glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)
if tok_files:
    os.environ["HF_TOKEN"] = open(tok_files[0]).read().strip()
print("HF token found:", bool(tok_files))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)

import unsloth  # must precede transformers/trl/peft for Unsloth's patches

tars = glob.glob("/kaggle/input/**/indicfin_src.tar.gz", recursive=True)
if tars:
    tarfile.open(tars[0]).extractall("/kaggle/working/indicfin")
    sys.path.insert(0, "/kaggle/working/indicfin/src")
else:
    pkg = glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)
    sys.path.insert(0, os.path.dirname(os.path.dirname(pkg[0])))
data = glob.glob("/kaggle/input/**/sft_smoke.jsonl", recursive=True)[0]
print("data:", data)

from huggingface_hub import login

login(os.environ["HF_TOKEN"])

# %% Does AlignTune expose a completion-only option? (search the whole package)
import aligntune
from aligntune.backends.unsloth.sft.sft import UnslothSFTTrainer

root = os.path.dirname(aligntune.__file__)
for path in glob.glob(root + "/**/*.py", recursive=True):
    for i, line in enumerate(open(path, encoding="utf-8", errors="ignore")):
        if any(k in line for k in ["responses_only", "completion_only_loss", "assistant_only_loss"]):
            print(f"{path[len(root):]}:{i}: {line.rstrip()[:160]}")
print("\n##### UnslothSFTTrainer.train / setup_trainer (head)")
for name in ["train", "setup_trainer"]:
    print("\n".join(inspect.getsource(getattr(UnslothSFTTrainer, name)).splitlines()[:45]), "\n-----")

# %% Tiny Aya chat-turn markers (instruction/response boundaries for the loss mask)
from transformers import AutoTokenizer

from indicfin.prompts import SYSTEM_PROMPT

tok = AutoTokenizer.from_pretrained("CohereLabs/tiny-aya-global")
conv = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "QQQ"}]
with_gen = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
full = tok.apply_chat_template(conv + [{"role": "assistant", "content": "AAA"}], tokenize=False)
print(repr(full))
RESPONSE_PART = with_gen.split("QQQ")[1]  # text between the user content and the assistant content
sys_end = with_gen.index(SYSTEM_PROMPT) + len(SYSTEM_PROMPT)
INSTRUCTION_PART = with_gen[sys_end:with_gen.index("QQQ")]
print("INSTRUCTION_PART:", repr(INSTRUCTION_PART), "\nRESPONSE_PART:", repr(RESPONSE_PART))

# %% Patch: wrap AlignTune's inner HF trainer with Unsloth's train_on_responses_only, then verify the mask
from unsloth.chat_templates import train_on_responses_only

MASK_CHECK = {}
_orig_setup_trainer = UnslothSFTTrainer.setup_trainer


def _setup_trainer_completion_only(self, *a, **k):
    r = _orig_setup_trainer(self, *a, **k)
    self.trainer = train_on_responses_only(self.trainer, instruction_part=INSTRUCTION_PART.strip() or INSTRUCTION_PART,
                                           response_part=RESPONSE_PART.strip() or RESPONSE_PART)
    batch = next(iter(self.trainer.get_train_dataloader()))
    ids, labels = batch["input_ids"][0], batch["labels"][0]
    trained = self.tokenizer.decode(ids[labels != -100])
    MASK_CHECK.update(total_tokens=int((ids != self.tokenizer.pad_token_id).sum()),
                      trained_tokens=int((labels != -100).sum()), trained_text=trained)
    print("TOKENS COUNTED IN LOSS:\n" + trained)
    return r


UnslothSFTTrainer.setup_trainer = _setup_trainer_completion_only

# %% Train 20 steps (completion-only)
import torch

COMMON = dict(
    model_name="CohereLabs/tiny-aya-global", dataset_name=data, max_steps=20, num_epochs=1,
    batch_size=2, gradient_accumulation_steps=8, learning_rate=1e-4, max_seq_length=768,
    use_peft=True, lora_r=32, lora_alpha=64, lora_dropout=0.05,
    lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    quantization={"load_in_4bit": True}, precision="fp16", seed=42, device_map={"": 0},
)
RESULT = {}
out = "/kaggle/working/sft_unsloth"
try:
    torch.cuda.reset_peak_memory_stats()
    trainer = aligntune.create_sft_trainer(backend="unsloth", output_dir=out, use_unsloth=True, **COMMON)
    t1 = time.time()
    res = trainer.train()
    train_s = time.time() - t1
    print("train() returned:", str(res)[:1500])
    trainer.save_model(out + "/final")
    RESULT = {"ok": True, "train_s": round(train_s), "s_per_step": round(train_s / 20, 1),
              "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
except Exception as e:
    traceback.print_exc()
    RESULT = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:1500]}"}

# %% Summary (assert the mask really excludes system prompt + question)
mask_ok = bool(MASK_CHECK) and "boxed" in MASK_CHECK["trained_text"] \
    and SYSTEM_PROMPT[:40] not in MASK_CHECK["trained_text"]
RESULT.update(completion_only=mask_ok, **{k: v for k, v in MASK_CHECK.items() if k != "trained_text"})
json.dump(RESULT, open("/kaggle/working/sft_smoke.json", "w"), indent=1)
print(json.dumps(RESULT, indent=1))

# %% Free disk in /kaggle/working: keep only the final adapter (checkpoints are large and not needed)
import shutil

for d in glob.glob(out + "/checkpoint-*"):
    shutil.rmtree(d, ignore_errors=True)

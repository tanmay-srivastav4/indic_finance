# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 18: why does the final adapter run to max_new_tokens? Print raw generated tokens (special tokens kept),
# then re-time with extra stop ids. 4 `select` questions, final adapter + E1 SFT, batch 1.

# %%
import glob, json, os, subprocess, sys, time

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], check=True)
import unsloth  # noqa: F401

root = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/indicfin/prompts.py", recursive=True)[0])))
sys.path.insert(0, root + "/src")
import torch
from unsloth import FastLanguageModel

from indicfin.prompts import messages

rows = [json.loads(x) for x in open(glob.glob("/kaggle/input/**/select.jsonl", recursive=True)[0], encoding="utf-8").read().split("\n") if x][:4]


def adapter(kernel, sub):
    return os.path.dirname(glob.glob(f"/kaggle/input/**/{kernel}/**/{sub}/final/adapter_config.json", recursive=True)[0])


for name, path in (("final", adapter("indicfin-12-e3", "grpo_c")), ("sft", adapter("indicfin-03-sft", "sft1"))):
    model, tok = FastLanguageModel.from_pretrained(path, max_seq_length=2048, load_in_4bit=True, dtype=None)
    FastLanguageModel.for_inference(model)
    print(name, "eos", tok.eos_token, tok.eos_token_id, "gen_config eos", model.generation_config.eos_token_id)
    stop_ids = sorted({tok.convert_tokens_to_ids(t) for t in ("<|END_OF_TURN_TOKEN|>", "<|END_RESPONSE|>")} | {tok.eos_token_id})
    print("stop ids", stop_ids, [tok.convert_ids_to_tokens(i) for i in stop_ids])
    for r in rows[:2]:
        enc = tok(tok.apply_chat_template(messages(r["question"]), add_generation_prompt=True, tokenize=False),
                  return_tensors="pt", add_special_tokens=False).to("cuda")
        for label, kw in (("default", {}), ("extra_stop", {"eos_token_id": stop_ids})):
            t0 = time.time()
            g = model.generate(**enc, max_new_tokens=400, do_sample=False, **kw)
            new = g[0, enc["input_ids"].shape[1]:]
            raw = tok.decode(new, skip_special_tokens=False)
            print(f"--- {name} {label}: {len(new)} tokens, {time.time() - t0:.1f}s\n{raw[:900]!r}\n...tail: {raw[-300:]!r}", flush=True)
    del model
    torch.cuda.empty_cache()

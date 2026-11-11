# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 17: throughput for ROI (spec 10). Final adapter vs base, Kaggle T4, plain HF generate (4-bit, as evaluated).
# v2: with explicit stop ids (v1 showed generation never stopped). 96 `select` questions (not test), batch 1 (latency) and batch 16 (throughput); output tokens counted exactly.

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

from indicfin.evaluation.generate import stop_ids
from indicfin.prompts import messages

rows = [json.loads(x) for x in open(glob.glob("/kaggle/input/**/select.jsonl", recursive=True)[0], encoding="utf-8").read().split("\n") if x][:96]
FINAL = os.path.dirname(glob.glob("/kaggle/input/**/indicfin-12-e3/**/grpo_c/final/adapter_config.json", recursive=True)[0])
RES = {"gpu": torch.cuda.get_device_name(0), "n": len(rows)}


def bench(name, path):
    model, tok = FastLanguageModel.from_pretrained(path, max_seq_length=2048, load_in_4bit=True, dtype=None)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    texts = [tok.apply_chat_template(messages(r["question"]), add_generation_prompt=True, tokenize=False) for r in rows]
    out = {}
    for bs in (1, 16):
        n_in = n_out = 0
        torch.cuda.synchronize()
        t0 = time.time()
        for i in range(0, len(texts) if bs > 1 else 24, bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id,
                                   eos_token_id=stop_ids(tok))
            new = g[:, enc["input_ids"].shape[1]:]
            n_out += int(sum(((row != tok.pad_token_id) & ~torch.isin(row, torch.tensor(stop_ids(tok), device=row.device))).sum() for row in new))
            n_in += int(enc["attention_mask"].sum())
        torch.cuda.synchronize()
        dt = time.time() - t0
        q = len(texts) if bs > 1 else 24
        out[f"bs{bs}"] = {"questions": q, "seconds": round(dt, 1), "q_per_s": round(q / dt, 3),
                          "out_tokens_per_q": round(n_out / q, 1), "in_tokens_per_q": round(n_in / q, 1),
                          "out_tokens_per_s": round(n_out / dt, 1), "latency_s": round(dt / q, 2) if bs == 1 else None}
        print(name, bs, out[f"bs{bs}"], flush=True)
    del model
    torch.cuda.empty_cache()
    return out


RES["final"] = bench("final", FINAL)
RES["base"] = bench("base", "CohereLabs/tiny-aya-global")
json.dump(RES, open("/kaggle/working/throughput.json", "w"), indent=1)
print(json.dumps(RES, indent=1))

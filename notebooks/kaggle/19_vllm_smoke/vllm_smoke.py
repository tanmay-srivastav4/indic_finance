# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 19: can vLLM serve Tiny Aya (+ our adapter) on a T4? Speed for the benchmark suite.
# Adapter merged into an fp16 copy in /kaggle/working for inference only (never published). 128 GSM8K questions.

# %%
import glob, json, os, subprocess, sys, time

os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "math-verify[antlr4_13_2]"], capture_output=True, text=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # peft rejects Kaggle's old torchao; unused
print(r.stdout[-2000:], r.stderr[-3000:])
import torch, transformers, vllm

print("torch", torch.__version__, "transformers", transformers.__version__, "vllm", vllm.__version__, torch.cuda.device_count())

# %% merge the final adapter into fp16 (inference copy only)
from huggingface_hub import login

login(os.environ["HF_TOKEN"])
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "CohereLabs/tiny-aya-global"
ADP = os.path.dirname(glob.glob("/kaggle/input/**/indicfin-12-e3/**/grpo_c/final/adapter_config.json", recursive=True)[0])
t0 = time.time()
m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, low_cpu_mem_usage=True)
m = PeftModel.from_pretrained(m, ADP).merge_and_unload()
m.save_pretrained("/kaggle/working/merged_grpo3", safe_serialization=True)
AutoTokenizer.from_pretrained(BASE).save_pretrained("/kaggle/working/merged_grpo3")
del m
print(f"merged in {time.time() - t0:.0f}s")

# %% vLLM speed + sanity accuracy
from datasets import load_dataset
from vllm import LLM, SamplingParams

tok = AutoTokenizer.from_pretrained(BASE)
SYS = "Solve the problem step by step. End with the final answer in \boxed{}."
ds = load_dataset("openai/gsm8k", "main", split="test").select(range(128))
prompts = [tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": q}],
                                   add_generation_prompt=True, tokenize=False) for q in ds["question"]]
stop = [tok.convert_tokens_to_ids(t) for t in ("<|END_OF_TURN_TOKEN|>", "<|END_RESPONSE|>")]
for name, path in (("grpo3", "/kaggle/working/merged_grpo3"),):
    llm = LLM(model=path, tokenizer=BASE, dtype="half", max_model_len=2048, gpu_memory_utilization=0.85, enforce_eager=False)
    sp = SamplingParams(temperature=0, max_tokens=512, stop_token_ids=stop)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    dt = time.time() - t0
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    from math_verify import parse, verify as mverify
    acc = sum(mverify(parse(g.split("####")[-1]), parse(o.outputs[0].text)) for g, o in zip(ds["answer"], outs)) / len(outs)
    print(f"{name}: {len(outs)} q in {dt:.0f}s = {len(outs)/dt:.2f} q/s, {ntok/dt:.0f} tok/s, acc~{acc:.3f}")
    print(outs[0].outputs[0].text[:500])
    del llm
    import gc; gc.collect(); torch.cuda.empty_cache()

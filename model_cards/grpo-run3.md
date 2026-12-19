---
base_model: CohereLabs/tiny-aya-global
library_name: peft
license: cc-by-nc-4.0
language: [en, hi]
pipeline_tag: text-generation
datasets: [tanmay891/indicfin-data]
tags: [lora, qlora, grpo, rlvr, verifiable-rewards, reverse-curriculum, math, finance, india, hindi, hinglish, aligntune]
---

# Tiny Aya IndicFinance Reasoner — final model (VeRC-GRPO, run 3)

LoRA adapter for [CohereLabs/tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global) (3.35B) that solves
**Indian personal-finance calculations** (GST, discounts, simple/compound interest, EMI) step by step in **English,
Hindi and Hinglish**. Every answer ends with a re-executable `calc:` line and one `\boxed{}` answer, or
`\boxed{INSUFFICIENT}` when a required number is missing.

Built for the Lexsi Labs × Cohere Labs × Hugging Face AI Safety & Alignment Hackathon (Track 1, Problem Statement 6:
step-by-step reasoning with automatically checkable answers, using reward-based training).
Code: https://github.com/tanmay-srivastav4/indic_finance · Data: [tanmay891/indicfin-data](https://huggingface.co/datasets/tanmay891/indicfin-data)

## Results (frozen test splits, evaluated once, greedy, same system prompt for every system)

| System | In-family acc (en / hi / hinglish) | Model + calculator* | Held-out families | Abstain recall | False abstain |
|---|---|---|---|---|---|
| Base Tiny Aya Global | 11.3% (11 / 16 / 7) | 12.4% | 11.3% | 8.8% | 0.9% |
| SFT (E1) | 21.6% | 84.9% | 9.3% | 91.2% | 0.2% |
| **This model (GRPO-3)** | **20.2%** (22 / 21 / 18) | **98.9%** | **18.0%** | **92.2%** | **0.2%** |

\* *Model + calculator*: the final answer is the value of the model's own `calc:` line, executed in our AST sandbox
(program-aided answer). Splits: `test_infamily` 450 (150 per language), `test_heldout` 150 (two problem types never
seen in training: discount-then-GST, total loan interest), `test_abstain` 102 (one required number removed).
Paired bootstrap vs base (AuditKIT): in-family +8.9 pts (p<0.001), model+calculator +86.4 (p<0.001), held-out
+6.7 (p=0.04), abstain recall +83.3 (p<0.001).

The base model wrote a runnable `calc:` line in only 10 of 450 in-family answers; otherwise its boxed answer is
scored, so its 12.4% does not measure how well it knows the formulas.
In-family questions use the same templates as the training data with new numbers. With the calculator, the two held-out
problem types score 27.3%.

**Reading the numbers.** The model almost always writes the right formula (98.9%) but often slips in the mental
arithmetic of the boxed number (20.2%). Use the `calc:` line: run it through a calculator (our sandbox:
`indicfin.calc.sandbox.evaluate`) and you get the program-aided answer. The demo does this live.

## Intended use and output format

System prompt (use it exactly; all results above use it):

> You are a careful financial calculator for Indian users. Solve the problem step by step in the same language as the
> question. Then write `calc:` followed by one arithmetic expression, using the numbers from the question, that
> computes the answer. End with the final answer in `\boxed{}`. If the question does not give enough information to
> compute the answer, say what is missing and answer `\boxed{INSUFFICIENT}`. Do not give financial advice.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

SYSTEM_PROMPT = "You are a careful financial calculator for Indian users. ..."  # the full text quoted above
base = "CohereLabs/tiny-aya-global"  # gated: accept its licence first
tok = AutoTokenizer.from_pretrained(base)
model = PeftModel.from_pretrained(
    AutoModelForCausalLM.from_pretrained(base, device_map="auto"), "tanmay891/tiny-aya-indicfin-grpo-run3"
)
msgs = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": "₹2,00,000 का लोन 12% सालाना ब्याज पर 24 महीने के लिए है। EMI कितनी होगी?"},
]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
stop = [tok.convert_tokens_to_ids(t) for t in ("<|END_OF_TURN_TOKEN|>", "<|END_RESPONSE|>")]  # needed: see note
out = model.generate(ids, max_new_tokens=400, do_sample=False, eos_token_id=stop)
print(tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True))
```

**Note:** pass these stop ids. The loaded `generation_config` end-of-sequence id differs from Tiny Aya's end-of-turn
token, so without them generation repeats `<|END_OF_TURN_TOKEN|>` until `max_new_tokens` (the visible answer is the
same, but ~10x slower).

## Training

All training on free Kaggle T4s (fp16, QLoRA 4-bit, LoRA r=32 / alpha=64 on all linear layers, 1.8% of parameters).
Pipeline: our generator → **CuratorKIT** → **AlignTune** (Unsloth backend) → **AuditKIT** evaluation.

1. **SFT-3** (AlignTune SFT, completion-only loss): 3,004 code-written, verifier-checked finance solutions (all tiers,
   ~15% unanswerable) + 1,000 GSM8K problems converted to the same format and curated with CuratorKIT (our verifier as
   the numeric gate, minhash dedup, provenance export). 1 epoch, lr 1e-4.
2. **VeRC-GRPO** (AlignTune GRPO): verifiable reverse curriculum. Three phases (30 / 40 / 120 steps): problems the SFT
   model never solved get the first gold steps as a prefix in the assistant turn, removed phase by phase (guided →
   lightly guided → unguided). 8 generations per prompt, lr 5e-6, beta 0, 20% GSM8K prompts per phase.
   Rewards are programs only: correctness (1.0), format (0.1), calc consistency (0.1), calc correct against the gold
   value (0.2), verifiable intermediate step values (0.3 → 0.15), language fidelity (0.1).

Method lineage: IRIS (ACL 2026) reverse curriculum, made verifiable (exact step values from code instead of cosine
similarity), plus GanitLLM's language reward and Fin-R1's SFT → RL order.

## Limitations

- Mental arithmetic is the bottleneck: boxed answers are often off; the `calc:` line is the reliable part.
- Held-out problem types (combined formulas) remain hard (18% boxed, 27% with calculator).
- **General maths regresses**: GSM8K-en 69.6% → 52.0%, GSM8K-Hindi 56.2% → 45.8% vs base. The trained format
  makes answers ~3× shorter; adding GSM8K data in the same short format did not recover it.
- On real exam questions (BhashaBench-Finance quantitative MCQs, 500) it is about level with base (9.2% vs 8.0%).
- Training/test questions are template-generated; real user questions are messier. Not financial advice.

## Licence

Adapter only (no merged weights), CC-BY-NC-4.0, following Tiny Aya's licence and the Cohere acceptable-use policy.
AlignTune's Unsloth backend bundles AGPL components (training-time only).

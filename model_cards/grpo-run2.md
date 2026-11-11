---
base_model: CohereLabs/tiny-aya-global
library_name: peft
license: cc-by-nc-4.0
language: [en, hi]
pipeline_tag: text-generation
datasets: [tanmay891/indicfin-data]
tags: [lora, qlora, grpo, rlvr, verifiable-rewards, reverse-curriculum, math, finance, india, hindi, hinglish, aligntune]
---

# Tiny Aya IndicFinance Reasoner — E2 run 2 — VeRC-GRPO (8 generations, calc-correct reward)

LoRA adapter for [CohereLabs/tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global), an intermediate
system of the IndicFinance Reasoner project (Indian money maths in English, Hindi, Hinglish with a re-executable
`calc:` line and `\boxed{}` / `\boxed{INSUFFICIENT}` answers).

**The final model is [tanmay891/tiny-aya-indicfin-grpo-run3](https://huggingface.co/tanmay891/tiny-aya-indicfin-grpo-run3)**
— see its card for the full method, usage (system prompt is required), results table and limitations.

- **Training:** From E1: phases 30/40/120 steps, 8 generations per prompt, + calc_correct reward, EMI/CI oversampled.
- **Results:** test_infamily 22.7% · model+calculator 84.9% · held-out 10.7% · abstain recall 95.1%
- Code: https://github.com/tanmay-srivastav4/indic_finance · Data: https://huggingface.co/datasets/tanmay891/indicfin-data
- Adapter only, CC-BY-NC-4.0 (Tiny Aya licence + Cohere acceptable-use policy). Not financial advice.

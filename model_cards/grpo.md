---
base_model: CohereLabs/tiny-aya-global
library_name: peft
license: cc-by-nc-4.0
language: [en, hi]
pipeline_tag: text-generation
datasets: [tanmay891/indicfin-data]
tags: [lora, qlora, grpo, rlvr, verifiable-rewards, reverse-curriculum, math, finance, india, hindi, hinglish, aligntune]
---

# Tiny Aya IndicFinance Reasoner — E2 run 1 — VeRC-GRPO (4 generations)

LoRA adapter for [CohereLabs/tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global), an intermediate
system of the IndicFinance Reasoner project (Indian money maths in English, Hindi, Hinglish with a re-executable
`calc:` line and `\boxed{}` / `\boxed{INSUFFICIENT}` answers).

**The final model is [tanmay891/tiny-aya-indicfin-grpo-run3](https://huggingface.co/tanmay891/tiny-aya-indicfin-grpo-run3)**
— see its card for the full method, usage (system prompt is required), results table and limitations.

- **Training:** From E1: VeRC-GRPO phases A/B/C = 30/40/80 steps, 4 generations per prompt, beta 0, rewards correctness/format/calc/process/language.
- **Results:** dev 32.0% (SFT 27.3%); select 40.9% (SFT 40.7%, n.s.). Not evaluated on test; superseded by run 2 and run 3.
- Code: https://github.com/tanmay-srivastav4/indic_finance · Data: https://huggingface.co/datasets/tanmay891/indicfin-data
- Adapter only, CC-BY-NC-4.0 (Tiny Aya licence + Cohere acceptable-use policy). Not financial advice.

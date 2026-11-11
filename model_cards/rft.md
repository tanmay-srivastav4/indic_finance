---
base_model: CohereLabs/tiny-aya-global
library_name: peft
license: cc-by-nc-4.0
language: [en, hi]
pipeline_tag: text-generation
datasets: [tanmay891/indicfin-data]
tags: [lora, qlora, grpo, rlvr, verifiable-rewards, reverse-curriculum, math, finance, india, hindi, hinglish, aligntune]
---

# Tiny Aya IndicFinance Reasoner — E2b — rejection-sampling fine-tuning

LoRA adapter for [CohereLabs/tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global), an intermediate
system of the IndicFinance Reasoner project (Indian money maths in English, Hindi, Hinglish with a re-executable
`calc:` line and `\boxed{}` / `\boxed{INSUFFICIENT}` answers).

**The final model is [tanmay891/tiny-aya-indicfin-grpo-run3](https://huggingface.co/tanmay891/tiny-aya-indicfin-grpo-run3)**
— see its card for the full method, usage (system prompt is required), results table and limitations.

- **Training:** From E1: 8 samples per unguided-pool problem + 4 per lightly guided prompt; kept 1,162 verifier-passing solutions (correct and calc-consistent); SFT 1 epoch, lr 5e-5.
- **Results:** test_infamily 20.0% · model+calculator 84.7% · held-out 12.0% · abstain recall 91.2%
- Code: https://github.com/tanmay-srivastav4/indic_finance · Data: https://huggingface.co/datasets/tanmay891/indicfin-data
- Adapter only, CC-BY-NC-4.0 (Tiny Aya licence + Cohere acceptable-use policy). Not financial advice.

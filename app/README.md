---
title: IndicFinance Reasoner
emoji: 🧮
colorFrom: indigo
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-nc-4.0
short_description: Checkable Indian money maths in English, Hindi, Hinglish
---

# IndicFinance Reasoner — demo

Tiny Aya Global (3.35B) post-trained with verifiable rewards (curriculum SFT → VeRC-GRPO) to solve Indian personal-
finance calculations step by step, ending with a re-executable `calc:` line and one `\boxed{}` answer, or
`\boxed{INSUFFICIENT}` when a required number is missing.

- Live: our LoRA adapter on `CohereLabs/tiny-aya-global` (gated; the Space uses an `HF_TOKEN` secret).
- Presets show the base model's answer to the same prompt, precomputed.
- Every answer's `calc:` line is re-executed in an AST sandbox and checked with the same verifier used for training
  rewards and evaluation.

Code: https://github.com/tanmay-srivastav4/indic_finance · Data: https://huggingface.co/datasets/tanmay891/indicfin-data

Not financial advice. Research prototype.

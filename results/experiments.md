# Run log (newest first) — spec 9.5

## E1-run1 · 2026-11-10 · curriculum SFT (full) · tiny-aya-global · Kaggle T4 · account A (tanmay891)
- kernel: tanmay891/indicfin-03-sft v2 · data: frozen splits (configs/FROZEN.json) · config: configs/sft.yaml
- launched 01:44 automatically after the smoke run passed · results: pending

## SMOKE-sft-entrypoint · 2026-11-10 · Kaggle T4 · account A
- kernel: indicfin-03-sft v1 (SMOKE=True: 5 steps/stage, 16 dev rows) · GPU-h ≈ 0.15
- stage1 rows 2583, loss 1.19 · stage2 rows 1617, loss 0.78 (continues stage-1 LoRA) · dev format 1.00, acc 0.06 (n=16)

## GO/NO-GO-3 grpo-smoke · 2026-11-10 · Kaggle T4 · account A
- kernel: indicfin-02-grpo-smoke v2 · base model (no SFT) · phase-C settings: 4 prompts x 4 gens, max 320 tokens
- steps 10 · s/step 77 steady (first step 225; mean 100) · peak 5.18 GB · NaN restarts 0 · **gate: proceed**
- rewards called 160x each with all columns; means: correct 0.13 · format 0.44 · calc 0.01 · process 0.02 · lang 0.66
- truncation (clipped ratio) ~0.6 on base model · grad_norm 0.27–0.62 · KL 1e-4 → 5e-4
- v1 failed: AlignTune/CuratorKIT renamed column `answer` → fixed by `gold_answer` (docs/toolkit_feedback.md #2)

## GO/NO-GO-2 sft-smoke · 2026-11-10 · Kaggle T4 · account A
- kernel: indicfin-01-sft-smoke v3 · 50 English rows · 20 steps · unsloth backend
- s/step 13.9 · peak 11.67 GB · loss 1.83 → 0.60 · completion-only verified (59/583 tokens trained)

## GO/NO-GO-1 env · 2026-11-09 · Kaggle 2x T4 · account A
- aligntune 0.1.32 · transformers 5.20.2 · trl 1.7.1 · unsloth 2026.7.2 · torch 2.11 · no vLLM
- secrets unavailable to API-pushed kernels → HF token via private dataset tanmay891/indicfin-secrets

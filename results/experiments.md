# Run log (newest first) — spec 9.5

## THROUGHPUT / ROI · 2026-11-12 · kernels indicfin-17-throughput v1/v2, indicfin-18-stop · account A
- v1: final model ran to max_new_tokens (400) on every answer; kernel 18 showed it emits <|END_RESPONSE|>
  <|END_OF_TURN_TOKEN|> correctly but generation_config eos id (3) != tokenizer end-of-turn (6) → repeated
  <|END_OF_TURN_TOKEN|>. Decoded answers unaffected (scores stand); fixed with explicit stop_ids in generate()
- v2 (fixed), T4 4-bit HF generate, 96 select questions, ~520 input tokens: final 71 out tokens/answer, 9.8 s
  latency, 0.75 q/s at batch 16 · base 191–203 tokens, 14.4 s, 0.36 q/s
- ROI (T4 $0.35/h GCP on-demand; GPT-5 mini $0.25/$2.00; Command A $2.50/$10.00 per 1M; checked 12 Nov 2026):
  final ~$130 per 1M queries · base ~$270 · GPT-5 mini ~$530–2,130 · Command A ~$3,300–11,300

## FINAL EVALUATION (test splits, run once) · 2026-11-11 20:03–~23:20 · kernel indicfin-15-final · account A
- systems: E0 base (same system prompt, 0-shot), E1 SFT, E2b RFT, E2 GRPO run 2 C, E3 SFT-3, final GRPO-3 C
- splits: test_infamily 450 (answerable only) · test_heldout 150 (2 unseen families) · test_abstain 102 · BhashaBench 500
- scored with the AuditKIT harness (scripts/score_final.py → results/metrics/final.{json,md}); raw outputs in
  results/raw_outputs/final/

| System | in-family acc | en / hi / hinglish | model+calc | held-out acc | held-out model+calc | abstain recall | false-abstain (in-family) | BhashaBench |
|---|---|---|---|---|---|---|---|---|
| E0 base | 0.113 | 0.11 / 0.16 / 0.07 | 0.124 | 0.113 | 0.113 | 0.088 | 0.009 | 0.080 |
| E1 SFT | 0.216 | 0.21 / 0.23 / 0.21 | 0.849 | 0.093 | 0.273 | 0.912 | 0.002 | 0.128 |
| E2b RFT | 0.200 | 0.21 / 0.19 / 0.20 | 0.847 | 0.120 | 0.247 | 0.912 | 0.016 | – |
| E2 GRPO run 2 | 0.227 | 0.22 / 0.23 / 0.23 | 0.849 | 0.107 | 0.287 | 0.951 | 0.009 | 0.118 |
| E3 SFT-3 | 0.200 | 0.21 / 0.21 / 0.18 | 0.989 | 0.187 | 0.327 | 0.873 | 0.000 | 0.082 |
| **final: GRPO-3** | 0.202 | 0.22 / 0.21 / 0.18 | 0.989 | 0.180 | 0.273 | 0.922 | 0.002 | 0.092 |

- final vs base (AuditKIT paired bootstrap): in-family +8.9 pts (p<0.001) · model+calculator +86.4 (p<0.001) ·
  held-out +6.7 (p=0.04), held-out model+calc +16.0 (p<0.001) · abstain recall +83.3 (p<0.001)
- honest notes: test_infamily has no unanswerable items, so accuracy = arithmetic + formula; GRPO's model-only gain
  over SFT seen on select does not show on test (E2 0.227 vs E1 0.216; final 0.202 vs SFT-3 0.200); reward training's
  test-visible gains are abstention (SFT-3 .873 → GRPO-3 .922) and false-abstain; held-out families stay hard
  (model+calc 27–33%: the composed discount→GST and loan-interest formulas are mostly not inferred)
- demo presets (fresh items): final model wrong on 3/5 boxed answers, but its calc line gives the exact gold on all 3;
  base invents an 18% GST rate on the missing-rate preset, final answers INSUFFICIENT

## MODEL FREEZE · 2026-11-11 ~17:30 · **final = GRPO-3 phase C** (tanmay891/tiny-aya-indicfin-grpo-run3)
- chosen on select (n=450), decided by the user: model+calculator 0.973 (+11.8 vs GRPO2 C, p=0.001), EMI formula
  learned, lowest false-abstain; model-only accuracy level with GRPO2 C (−2.7, p=0.10, n.s.)
- test splits evaluated once, after this entry (kernel indicfin-15-final)

## VERIFIER AUDIT (spec 7.1 gate) · 2026-11-11 · **PASSED**
- fixture tests/fixtures/verifier_audit.jsonl: 399 labelled cases (24 answerable + 9 unanswerable dev records x
  formats), en/hi/hinglish: plain, ₹ + Indian grouping, Rs. …/-, INR + Western grouping, LaTeX 	ext{₹}, rupees /
  रुपये, Devanagari digits, lakh/लाख words, rounding within tolerance (pass); beyond tolerance, one digit off, x10,
  lakh-vs-crore, missing box, two boxes, INSUFFICIENT on answerable, number on unanswerable, unparseable (fail)
- result: **0 false positives, 0 false negatives in every language** (tests/test_verifier_audit.py)
- real-output check (1,800 select generations from 4 models): 8 'unparseable' boxes are all malformed and wrong
  ('26357s', '12571++.65'); 0 correct verdicts with >1 number in the box; near misses inspected are true
  arithmetic errors (e.g. 1507.44 vs gold 1508.44, tol 0.75)

## E3 forgetting fix · 2026-11-11 10:30–~16:45 · kernel indicfin-12-e3 v3 · account A · GPU-h ≈ 8 (2 T4 part-time)
- data: GSM8K train → our format, verifier-gated in CuratorKIT (preprocessing_fn) + minhash dedup + provenance:
  5574/7473 kept → 1000 for SFT, 4574 for GRPO prompts
- SFT-3: from base, one stage, all finance tiers incl. EMI + 1000 GSM8K (4004 rows, 251 steps, loss 0.33)
- GRPO-3: run-2 settings from SFT-3, 20% GSM8K prompts per phase; s/step A 62 · B 59 · C 58
- adapters: tanmay891/tiny-aya-indicfin-sft3, tanmay891/tiny-aya-indicfin-grpo-run3
- **select (n=450)**: acc · model+calculator · abstain · false-abstain
  - SFT-3   0.391 · 0.962 · 0.876 · 0.000
  - GRPO-3 C 0.404 · **0.973** · 0.924 · 0.003   (GRPO2 C: 0.431 · 0.856 · 0.943 · 0.009)
  - AuditKIT paired vs GRPO2 C: accuracy −2.7 pts (p=0.10, n.s.); model+calculator **+11.8 pts (p=0.001)**
  - model+calculator by family: EMI **0.00 → 0.94** (SFT/GRPO2 never saw EMI SFT data; SFT-3 did), CI .82 → .98
- **GSM8K not recovered**: acc en / hi — base .696/.562 · GRPO2 C .568/.450 · SFT-3 .512/.426 · GRPO-3 C .520/.458
  - diagnosis: our format makes answers ~3x shorter on GSM8K (base 600 chars vs ours 200–310); base rarely writes a
    calc line (6%); ours always does and the single composed formula is often wrong on multi-step word problems
    (model+calc < model-only for ours). The regression comes from the compressed answer format, not the finance-only data,
    so GSM8K replay in the same terse format did not help
- smoke v1 failed (sft.run did not create out_dir; fixed), smoke v2 passed

## BhashaBench-Finance external · 2026-11-11 · kernel indicfin-14-bbf-eval · account A
- 500 real exam quant MCQs (250 en + 250 hi; 59 money); score = boxed number nearest the right option (±0.5%)
- acc (en / hi / money): base 0.080 (.084/.076/.153) · SFT 0.128 (.120/.136/.085) · GRPO2 C 0.118 (.120/.116/.051)
- all low (hard exam aptitude questions; ~100/500 answered INSUFFICIENT by every model incl. base); ours > base overall
  (+4–5 pts, Hindi 7.6 → 13.6) but money slice (n=59) lower than base

## AuditKIT harness · 2026-11-11
- src/indicfin/evaluation/harness.py: verifier metrics as AuditKIT scorers on saved generations (model="precomputed")
- reproduces select: SFT 0.4067, GRPO2 C 0.4311; AuditKIT paired bootstrap: +2.4 pts, p=0.054 (not significant)

## SELECT + GSM8K · 2026-11-10 22:50–01:25 · kernel indicfin-11-select v1 · account A · GPU-h ≈ 5.1 (2 T4)
- generation finished for all 14 jobs; the in-kernel scoring cell crashed on 1 GSM8K-Hi gold written `### 27`
  (fixed in the notebook); scored locally from the saved outputs (that item skipped: GSM8K-Hi n=249)
- **select (n=450, 105 unanswerable)**: acc · model+calculator · abstain recall · false-abstain · answerable-only acc
  - SFT      0.407 · 0.842 · 0.876 · 0.003 · 0.264
  - GRPO1 C  0.409 · 0.849 · 0.924 · 0.009 · 0.252
  - GRPO2 A  0.436 · 0.847 · 0.952 · 0.023 · 0.278
  - GRPO2 C  0.431 · 0.856 · 0.943 · 0.009 · 0.275
- paired vs SFT (bootstrap 10k, McNemar): GRPO2 A +2.9 pts [1.3, 4.7] p=0.002 · GRPO2 C +2.4 [0.0, 4.9] p=0.07 · GRPO1 C +0.2 (n.s.)
- reading: GRPO gain is mostly abstention (88% → 94–95%); answerable-only accuracy ~flat (26–28%); model+calculator ~85% for all
- **GSM8K regression** (250 each, greedy, same system prompt): acc en / hi
  - base 0.696 / 0.562 · SFT 0.560 / 0.470 · GRPO1 C 0.540 / 0.446 · GRPO2 A 0.564 / 0.442 · GRPO2 C 0.568 / 0.450
  - **−13 pts en, −11 pts hi vs base, caused by SFT** (GRPO ~neutral after it); spurious INSUFFICIENT on GSM8K-hi 5 (base) → 10–18

## E2-run2 VeRC-GRPO · 2026-11-10 18:15–~21:40 · kernel indicfin-09-grpo-run2 · account A · GPU-h ≈ 3.4
- base: SFT stage 1 · config configs/grpo2.yaml · data grpo2_{a,b,c} (A 120 · B 160 · C 480; boost emi=3, ci=3, disc_succ=2)
- changes vs run 1: num_generations 8, phase C 120 steps, + calc_correct_reward 0.2 · no separate smoke run
- s/step A 64 · B 59 · C 54 · peak 7.2 GB · NaN 0 · frac zero-std groups A .62 · B .67 · C .35 (run 1: .25–1.0)
- dev after A **0.327** (en .30 / hi .34 / hinglish .34) · calc_exec 0.853 · abstain .93 · false-abstain .016
- dev after B 0.313 · calc_exec 0.853 · abstain .93
- dev after C 0.300 (en/hi/hinglish .30) · calc_exec 0.847 · abstain .89 · false-abstain .008
- by family after A: ci .10 · disc_succ .10 · si .38 · emi .14 (vs run 1 C: .05 · .00 · .33 · .14)
- reading: run 1 C (0.320) vs run 2 A/C (0.327/0.300) are all within dev noise (±7); calc_correct reward mean .72–.81
- adapter pushed = phase C: tanmay891/tiny-aya-indicfin-grpo-run2 @ 2181ef3; phase A/B adapters in kernel output

## NEW METRIC calc_exec_accuracy ("model + calculator") · 2026-11-10
- answer = sandbox value of the model's own calc line when it evaluates, else the boxed answer; same verifier
- SFT stage 1 dev: model-only **0.273** → model + calculator **0.813**
- SFT answerable dev items: calc formula right 103/123 (84%) vs boxed right 22/123; EMI formula right 0/18 (wrong formula)

## E2-run1 VeRC-GRPO · 2026-11-10 16:05–~17:55 · kernel indicfin-05-grpo v2 · account A · GPU-h ≈ 1.8
- base: SFT stage 1 (tanmay891/tiny-aya-indicfin-sft) · config grpo.yaml (beta 0) · phase sets from the difficulty filter:
  A 120 (96 guided) · B 160 (144 guided) · C 320 (64 guided, 38 unanswerable); en ≥ 40% each
- s/step A 37 · B 33 · C 30 (completions ~60 tokens, clipped 0%) · peak 5.2 GB · NaN restarts 0
- dev acc after A **0.280** · B 0.273 · C **0.320** (en .32 / hi .30 / hinglish .34) vs SFT 0.273 (+4.7 pts; n=150 CI ≈ ±7, not yet significant)
- after C: format 1.00 · calc_ok 0.20 · abstain recall 0.85 · false-abstain 0.016
- by family SFT → C: gst_add .75→.79 · disc_single .38→.43 · gst_inc_base .33→.43 · si .24→.33 · emi .10→.14 · ci .00→.05 · disc_succ .05→.00
- watchlist: frac zero-std groups 0.25–1.0 (weak signal; num_generations 4) · length stable · no bonus-only rise
- adapter: tanmay891/tiny-aya-indicfin-grpo @ adc8f58
## E2b-run1 RFT · 2026-11-10 15:17–17:35 · kernel indicfin-06-rft v1 · account A · GPU-h ≈ 2.3 (2 T4 sampling + 1 T4 train)
- jobs 1087 (491 unguided ×8, 596 G1-guided ×4) → 6312 samples in 6.1k s → **1162 accepted rows (550 problems)**
- accepted by family: gst_add 437 · disc_single 268 · gst_inc_base 171 · si 152 · disc_succ 75 · emi 37 · ci 22 (skewed to easy)
- SFT 1 epoch from SFT stage 1, lr 5e-5: 73 steps, loss 0.10, 1.1k s
- dev acc **0.267** (en .26 / hi .26 / hinglish .28) vs SFT 0.273 → no gain (within CI) · format 0.99 · calc_ok 0.15 · abstain recall 0.78 · false-abstain 0.016
- by family vs SFT: emi .10→.14 · si .24→.29 · gst_inc_base .33→.19 · rest ≈ same
- adapter: tanmay891/tiny-aya-indicfin-rft (public)

## DIFFICULTY · 2026-11-10 · SFT stage-1 adapter · kernel indicfin-04-difficulty v1 · account A · GPU-h ≈ 4.9 (1 T4)
- 1200 rl_pool problems × 8 unguided samples, T 0.9: pass-count hist {0: 604, 1: 142, 2: 74, 3: 63, 4: 42, 5: 36, 6: 52, 7: 74, 8: 113}
- dropped 113 (8/8) · unguided-eligible 483 (1–7/8) · guided-only 604 (0/8) → reverse curriculum is load-bearing
- mean solve rate: gst_add .54 · disc_single .27 · si .18 · gst_inc_base .17 · disc_succ .05 · ci .00 · emi .00; unanswerable .64–.97
- HF check: repo was missing because the SFT run read hf_repo: None (stale code dataset), not a token problem; fixed by 08_push_sft
- s/step note: sampling ~14 s/problem on one T4 → notebook now samples on both T4s for reruns

## E0-dev · 2026-11-10 · base tiny-aya-global (4-bit) · same system prompt · Kaggle T4 · account A
- kernel: indicfin-07-baselines v1 · dev n=150 · greedy, max 400 tokens · GPU-h ≈ 0.4
- 0-shot: acc **0.040** (en .08 / hi .00 / hinglish .04) · format 0.95 · calc_ok 0.00 · abstain recall 0.04 · false-abstain 0.00
- 3-shot (same-language shots: T1, T2, unanswerable): acc **0.107** (en .14 / hi .10 / hinglish .08) · format 0.95 · calc_ok 0.15 · abstain recall 0.00
- base invents missing numbers (e.g. assumes 18% or 12% GST when the rate is absent) → demo preset for the honesty claim
- vs E1 SFT stage 1: acc 0.273 · abstain recall 0.70

## SMOKE-grpo-phases · 2026-11-10 · Kaggle T4 · account A
- kernel: indicfin-05-grpo v1 · SFT stage-1 adapter · provisional (unfiltered) phase sets · 2 steps/phase, dev n=16 · GPU-h ≈ 0.2
- A→B→C chain works on one LoRA; s/step A 138 (incl. warm-up) · B 61 · C 67 · peak 5.2 GB · format 1.00 · frac zero-std groups 0.5–0.75
- **KL ≈ 1.0 at step 1** → reference = base model under Unsloth, not the SFT adapter → beta set 0.04 → 0.0 (deviation from spec 8.5)

## E1-run1 · 2026-11-10 · curriculum SFT (full) · tiny-aya-global · Kaggle T4 · account A (tanmay891)
- kernel: tanmay891/indicfin-03-sft v2 · data: frozen splits (configs/FROZEN.json) · config: configs/sft.yaml
- launched 01:44 automatically after the smoke run passed · wall ≈ 1h05 · GPU-h ≈ 1.1
- stage1: 2583 rows, 162 steps, loss 0.21, 2.0k s · dev acc **0.273** (en .28 / hi .26 / hinglish .28) · format 0.99 · calc_ok 0.18 · abstain recall 0.70 · false-abstain 0.00
- stage2: 1617 rows, 102 steps, loss 0.21, 1.3k s · dev acc 0.260 (en .28 / hi .26 / hinglish .24) · format 1.00 · calc_ok 0.15 · abstain recall 0.78 · false-abstain 0.00
- by family (stage1 → stage2): gst_add .75→.79 · disc_single .38→.43 · si .24→.29 · gst_inc_base .33→.05 · disc_succ .05→.05 · ci .00→.05 · emi .10→.10
- best = stage1 (by dev acc). Adapters saved in kernel output (sft_run/sft{1,2}/final); published to tanmay891/tiny-aya-indicfin-sft via kernel indicfin-08-push-sft (original push skipped: stale code dataset had hf_repo null)
- reading: format/abstention learned; errors are almost all wrong_value (arithmetic), calc_ok low → GRPO needed; stage 2 cost gst_inc_base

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

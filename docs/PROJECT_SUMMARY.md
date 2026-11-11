# IndicFinance Reasoner — project summary (final state)

*State after the model freeze and final evaluation (12 Nov 2026). Every number below comes from the logged runs in
`results/experiments.md`; the final table is `results/metrics/final.md`.*

## 1. What we built, in one paragraph

We post-trained **Cohere Labs Tiny Aya Global (3.35B)** to solve **Indian personal-finance calculations**
(GST, discounts, simple/compound interest, EMI) **step by step in English, Hindi and Hinglish**. Every answer ends with
a **`calc:` line** (one arithmetic formula using the question's numbers) and exactly one **`\boxed{}`** answer, or
**`\boxed{INSUFFICIENT}`** when a required number is missing. Training is **reward-based with programs only** (no
LLM judge): the same verifier code is the training reward and the evaluation metric. Everything ran on **free Kaggle
T4 GPUs**, through the three hackathon toolkits **CuratorKIT → AlignTune → AuditKIT**.

**Final model:** `tanmay891/tiny-aya-indicfin-grpo-run3` (LoRA adapter; "E3 + VeRC-GRPO", phase C).

## 2. Final results (frozen test sets, evaluated once)

Same system prompt and greedy decoding for every system; scored with our verifier through AuditKIT.

| | Base Tiny Aya | **Final model** | Paired test (AuditKIT) |
|---|---|---|---|
| In-family accuracy (450 questions, 150/language) | 11.3% | **20.2%** | +8.9 pts, p<0.001 |
| — English / Hindi / Hinglish | 11 / 16 / 7 | 22 / 21 / 18 | |
| Model + calculator (model's own `calc:` executed) | 12.4% | **98.9%** | +86.4 pts, p<0.001 |
| Held-out problem types (150, never trained on) | 11.3% | **18.0%** | +6.7 pts, p=0.04 |
| Says INSUFFICIENT when a number is missing (102) | 8.8% | **92.2%** | +83.3 pts, p<0.001 |
| Says INSUFFICIENT wrongly (in-family) | 0.9% | **0.2%** | |
| BhashaBench-Finance exam MCQs (500, external) | 8.0% | 9.2% | |
| GSM8K English / Hindi (250 each, external) | 69.6% / 56.2% | 52.0% / 45.8% | regression (see §8) |

**Cost (ROI):** self-hosted on one T4 (4-bit, HF generate): 71 output tokens and 9.8 s per answer, 0.75 questions/s
at batch 16 → about **$130 per 1M queries** (T4 $0.35/h), vs ~$530–2,130 for GPT-5 mini and ~$3,300+ for Command A at
list prices (12 Nov 2026). `results/metrics/throughput.json`.

**Main finding:** the model almost always writes the right formula (98.9%) but its mental arithmetic slips
(354 of 359 in-family errors have a correct formula). Executing the `calc:` line fixes that.

## 3. Pipeline, start to finish

```
our generator ──► splits (frozen) ──► CuratorKIT (GSM8K replay) ──► AlignTune SFT ──► difficulty filter
   (code-computed answers)                                                    │
                                                                              ▼
 AuditKIT eval ◄── final test run (once) ◄── model selection (select split) ◄── AlignTune VeRC-GRPO
        ▲                                                                     (rewards = our verifier)
        └──────────────── same verifier + calc sandbox everywhere ────────────────────┘
```

| Step | What happened | How |
|---|---|---|
| 1. Data generation | 9 problem families × 3 languages, code-written solutions with exact step values, ~15% unanswerable; splits frozen with checksums | `src/indicfin/generation/build.py`, `families/`, `render/`, `configs/data.yaml` |
| 2. Verifier + sandbox | Answer checking (formats, tolerances, abstention) and safe formula execution | `src/indicfin/verifier/`, `src/indicfin/calc/sandbox.py` |
| 3. Verifier audit | 399 labelled cases × 3 languages: 0 false positives, 0 false negatives | `tests/test_verifier_audit.py`, `tests/fixtures/verifier_audit.jsonl` |
| 4. Baselines (E0) | Base model, same prompt, 0-shot / 3-shot | `notebooks/kaggle/07_baselines` |
| 5. Curriculum SFT (E1) | Easy → hard SFT, completion-only loss | `src/indicfin/training/sft.py`, `configs/sft.yaml`, notebook `03_sft` |
| 6. Difficulty filter | SFT model sampled 8× per problem → pass counts (604/1,200 never solved) | `src/indicfin/training/difficulty.py`, notebook `04_difficulty` |
| 7. VeRC-GRPO (E2 runs 1–2) | Guided → lightly guided → unguided phases; program rewards | `src/indicfin/training/grpo.py`, `curriculum.py`, `rewards/`, `configs/grpo*.yaml`, notebooks `05`, `09` |
| 8. RFT (E2b) | Keep verifier-passing self-samples, fine-tune | `src/indicfin/training/rft.py`, notebook `06_rft` |
| 9. Model selection | Fresh 450-question `select` split + GSM8K check | notebook `11_select` |
| 10. Forgetting fix (E3) | GSM8K curated with CuratorKIT; SFT-3 on all tiers + GSM8K; GRPO-3 | `src/indicfin/curation/gsm8k.py`, `configs/sft3.yaml`, `grpo3.yaml`, notebook `12_e3` |
| 11. External set | BhashaBench-Finance quantitative MCQs (real exam questions) | `src/indicfin/evaluation/external.py`, notebooks `13`, `14` |
| 12. Freeze + final eval | GRPO-3 phase C frozen; test sets run once for 6 systems | notebook `15_final`, `scripts/score_final.py` |
| 13. Release | Adapters + model cards, dataset, demo app, article, abstract | `model_cards/`, notebooks `08`, `10`, `16`, `app/`, `docs/` |

## 4. What each tool is used for

### Hackathon toolkits

| Toolkit | Used for | Where |
|---|---|---|
| **CuratorKIT** 0.1.24 | Curating the GSM8K replay set: our converter + verifier as `preprocessing_fn` (numeric gate), minhash near-duplicate removal, length filters, provenance export (manifest, `rejected.jsonl`, dataset card, checksums). 5,574 of 7,473 kept. | `src/indicfin/curation/gsm8k.py` |
| **AlignTune** 0.1.32 (Unsloth backend) | All training: SFT (`create_sft_trainer`), GRPO (`create_rl_trainer(algorithm="grpo")`), RFT (SFT on accepted samples). QLoRA 4-bit, fp16 on T4. | `src/indicfin/training/sft.py`, `grpo.py`, `rft.py` |
| **AuditKIT** 1.1.7 | Evaluation harness: our verifier metrics registered as AuditKIT scorers over saved generations (`model="precomputed"`); paired bootstrap significance for every comparison. | `src/indicfin/evaluation/harness.py`, `scripts/score_final.py` |

### Our own components

| Component | Purpose |
|---|---|
| Generator (`generation/`, `families/`, `render/`) | Creates every question and its exact, code-computed solution in 3 languages |
| Verifier (`verifier/`) | Decides if an answer is right: one box, number normalisation (₹, lakh/crore, Devanagari digits), tolerance, abstention |
| Calc sandbox (`calc/sandbox.py`) | Safely executes the `calc:` formula (AST whitelist); anti-gaming rule (must use ≥2 question numbers) |
| Rewards (`rewards/`) | GRPO rewards: correctness 1.0, format 0.1, calc consistency 0.1, calc correct 0.2, verifiable step values 0.3→0.15, language 0.1 |
| Curriculum (`training/curriculum.py`) | Builds guided prompts (gold steps as a prefix) and the 3 GRPO phases |
| Prompts (`prompts.py`) | One system prompt used for SFT data, GRPO, every evaluation and the demo |
| Batch runner (`evaluation/batch.py`) | Runs many (model, dataset) generation jobs per GPU process |
| Model + calculator metric (`evaluation/generate.py: calc_executed`) | Scores the answer obtained by executing the model's own formula |

### Infrastructure

| Thing | Used for |
|---|---|
| Kaggle (2× T4, account tanmay891) | All GPU work, via `kaggle kernels push` (`scripts/kpush.sh`); private datasets `indicfin-code` (code + data) and `indicfin-secrets` (HF token) |
| Hugging Face | Publishing adapters, dataset, model cards (via CPU Kaggle kernels, so no token touches the laptop) |
| GitHub | Code, notebooks, run log, results, raw outputs |
| Laptop | Code, tests (216), data generation, scoring; no training |

## 5. Data

| Split | Rows | Used for |
|---|---|---|
| `sft` | 3,004 | SFT training |
| `rl_pool` | 3,765 | Difficulty filter, GRPO and RFT prompts |
| `dev` | 150 | Development checks |
| `select` | 450 | Model selection (added after the freeze of the others; never trained on) |
| `test_infamily` / `test_heldout` / `test_abstain` | 450 / 150 / 102 | Final evaluation, run once |
| GSM8K replay (CuratorKIT) | 5,574 (1,000 SFT + rest GRPO prompts) | Forgetting fix |
| BhashaBench-Finance subset | 500 | External evaluation only |

Final model's training data: **4,004 SFT rows** (3,004 finance + 1,000 GSM8K) and **760 GRPO prompts**
(~6,100 sampled answers scored by the verifier).

## 6. Method: VeRC-GRPO

A verifiable version of IRIS's reverse curriculum: problems the SFT model never solves get the first gold solution
steps as a prefix in the assistant turn, removed over three phases (A guided 30 steps → B lightly guided 40 → C
unguided 120), 8 generations per prompt, ≥20% English, 20% GSM8K replay, β = 0 (Unsloth's KL reference was the base
model). Unlike IRIS, every reward is a program (exact step values instead of cosine similarity; one boxed answer
instead of "gold appears in the last 200 characters"), and the system prompt is identical in training and inference.

## 7. All systems trained (and why the final one won)

| ID | System | Adapter | Test in-family / model+calc / abstain |
|---|---|---|---|
| E0 | Base Tiny Aya Global | – | 11.3% / 12.4% / 8.8% |
| E1 | Curriculum SFT (stage 1) | `tiny-aya-indicfin-sft` | 21.6% / 84.9% / 91.2% |
| E2b | RFT | `tiny-aya-indicfin-rft` | 20.0% / 84.7% / 91.2% |
| E2 | VeRC-GRPO run 1 (4 gens) | `tiny-aya-indicfin-grpo` | not tested (superseded) |
| E2 | VeRC-GRPO run 2 (8 gens, calc-correct reward) | `tiny-aya-indicfin-grpo-run2` | 22.7% / 84.9% / 95.1% |
| E3 | SFT-3 (all tiers incl. EMI + GSM8K) | `tiny-aya-indicfin-sft3` | 20.0% / 98.9% / 87.3% |
| **Final** | **E3 + VeRC-GRPO (run 3, phase C)** | **`tiny-aya-indicfin-grpo-run3`** | **20.2% / 98.9% / 92.2%** |

Chosen on the `select` split (decided before the test run): model + calculator 97.3% vs 85.6% for GRPO run 2
(p=0.001), EMI formula learned (0% → 94%), fewest false abstentions; boxed accuracy statistically level.

## 8. Honest limitations

- Boxed (mental-arithmetic) accuracy is only 20%; the formula is the reliable output.
- On the test sets, reward training's gain over SFT is in abstention, not boxed accuracy; RFT gave no gain.
- Held-out combined formulas are mostly not inferred (total loan interest: EMI not multiplied by months).
- General maths regressed (GSM8K −17.6 pts English, −10.4 Hindi): the trained format makes answers ~3× shorter;
  GSM8K replay in the same format did not fix it.
- Questions are template-generated; Hindi/Hinglish templates not natively reviewed. Not financial advice.

## 9. Published artifacts

| Artifact | Link / path |
|---|---|
| Final adapter + card | https://huggingface.co/tanmay891/tiny-aya-indicfin-grpo-run3 |
| Other adapters (+ cards) | `tanmay891/tiny-aya-indicfin-{sft, rft, grpo, grpo-run2, sft3}` |
| Dataset (sft, rl_pool, dev) | https://huggingface.co/datasets/tanmay891/indicfin-data |
| Code, notebooks, run log, raw outputs | https://github.com/tanmay-srivastav4/indic_finance |
| Demo app | `app/` (Space creation blocked by HTTP 402 on the account — pending) |
| Article / abstract | `docs/article.md`, `docs/abstract.md` |
| Toolkit feedback | `docs/toolkit_feedback.md` |

## 10. Still open before submission (13 Nov)

1. HF Space: create on the website (or via hackathon credits), add the `HF_TOKEN` secret, then upload `app/`.
2. Add test splits + CuratorKIT provenance to `indicfin-data`.
3. File toolkit issues on GitHub (needs approval), link them in the article.
4. Publish the HF Article; fill and submit the form.

## 11. Reproduce

```bash
pip install -e ".[dev]" && pytest -q                                   # 216 tests incl. verifier audit
PYTHONPATH=src python -m indicfin.generation.build                       # all splits, byte-identical
PYTHONPATH=src python -m indicfin.curation.gsm8k                         # CuratorKIT GSM8K replay
bash scripts/kdata.sh "msg" data/...  &&  bash scripts/kpush.sh notebooks/kaggle/<nn_name>   # run a stage on Kaggle
PYTHONPATH=src python scripts/score_final.py --outputs results/raw_outputs/final            # final table
```

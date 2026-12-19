# Teaching a 3B model to show its working: checkable Indian money maths with verifiable rewards

*IndicFinance Reasoner — Lexsi AI Safety & Alignment Hackathon, Track 1, Problem Statement 6.*
*Model: [tanmay891/tiny-aya-indicfin-grpo-run3](https://huggingface.co/tanmay891/tiny-aya-indicfin-grpo-run3) ·
Data: [tanmay891/indicfin-data](https://huggingface.co/datasets/tanmay891/indicfin-data) ·
Code: [github.com/tanmay-srivastav4/indic_finance](https://github.com/tanmay-srivastav4/indic_finance)*

> **TL;DR.** We post-trained Cohere Labs **Tiny Aya Global (3.35B)** to solve Indian personal-finance calculations
> (GST, discounts, simple/compound interest, EMI) in **English, Hindi and Hinglish**, rewarded only by programs.
> Every answer ends with a `calc:` line that a sandbox re-executes. On frozen test sets, against the base model with
> the same prompt: boxed-answer accuracy **11.3% → 20.2%**, with a calculator running the
> model's own formula it reaches **98.9%** on trained problem types and **27.3%** on new ones, and it says "insufficient information" when a number is missing **8.8% → 92.2%**
> of the time (false abstentions 0.2%). The 3B model learned *what to compute*; *mental arithmetic* is what it still
> gets wrong — and the `calc:` line turns that into a solved problem. All on free Kaggle T4s, through
> **CuratorKIT → AlignTune → AuditKIT**.

## 1. Why this problem

Millions of people in India ask money questions every day — *"₹20 lakh ka home loan 9% pe 15 saal, EMI kitni?"*,
*"यह कीमत GST के साथ है या बिना?"* — often in Hindi or Hinglish. A wrong number here is costly, and a small model
that confidently invents one is worse than no answer. Problem Statement 6 asks for better step-by-step reasoning
where answers can be checked automatically. Personal-finance arithmetic fits exactly: every question has one correct
rupee amount that code can compute, so the **same program can be the reward during training and the metric at the
end**.

We set three claims and measured each:

1. **Correct** — more right answers than the base model, in all three languages, also on problem types never trained on.
2. **Checkable** — every answer carries a one-line formula that a sandbox re-runs; it must use the question's numbers
   and reproduce the boxed answer.
3. **Honest** — when a required number is missing, answer `\boxed{INSUFFICIENT}` instead of inventing one.

## 2. Data: generated, verified, curated

No open dataset fits (we checked: GSM8K/GSM8K-Hi are general school maths; FinQA reads company tables; BhashaBench-
Finance is multiple-choice exam knowledge; we found no Hinglish finance data). We wrote a **deterministic generator**:

- **9 problem families** (7 for training, 2 held out for testing only), Python `Decimal` solvers, family-specific
  tolerances (e.g. EMI: max(₹1, 0.1%)).
- **3 languages**, 4–5 phrasings per family per language, Indian number formats (1,00,000; lakh/crore; ₹ / Rs. / INR;
  ~10% Devanagari digits in Hindi). The three renderings of a problem share a `group_id`; splits are by group.
- **Code-written step-by-step solutions** with the exact value of every intermediate step — correct by construction and
  re-checked by the verifier before being written.
- **~15% unanswerable variants**: exactly one required number removed (*"EMI on ₹5 lakh at 10%"* — no tenure).
- Splits frozen with checksums; tests assert no group crosses splits and held-out families appear only in
  `test_heldout`. Published: [tanmay891/indicfin-data](https://huggingface.co/datasets/tanmay891/indicfin-data).

**CuratorKIT** curated the general-maths replay data (§5): GSM8K's 7,473 training problems were converted to our
format (numbered steps, one composed `calc:` formula, a boxed answer). Our verifier ran as CuratorKIT's
`preprocessing_fn`, so a problem was kept only if the converted solution verifies — **5,574 kept, 1,899 rejected** —
followed by minhash near-duplicate removal, length filters and CuratorKIT's provenance export (manifest,
`rejected.jsonl`, dataset card, checksums).

*Limitation we state up front:* questions are template-generated, so in-distribution scores are optimistic. That is
why we also report two held-out problem types and real external questions (§6).

## 3. The verifier, the sandbox and the rewards

**Verifier.** Exactly one `\boxed{}`; normalises Devanagari digits, ₹/Rs./INR/रुपये, Indian and Western grouping,
lakh/crore/हज़ार words; compares within the family tolerance; `INSUFFICIENT` is correct iff the question is
unanswerable. **Audit:** 399 hand-designed cases across the three languages (every answer format, near misses, wrong
scale, missing/multiple boxes, abstention cases): **0 false positives, 0 false negatives in every language**
(target: 0 FP, <1% FN). On 1,800 real model outputs we found no verdict a human would overturn.

**Calc sandbox.** The last `calc:` line is parsed with Python's `ast` and only arithmetic nodes are allowed (no names,
calls or attributes; bounded exponents; result cap). **Anti-gaming rule:** `calc_ok` only if the expression has an
operator, uses at least two numbers from the question (derived forms like 1.18 for 18% count) and evaluates to the
boxed value. `calc: 2655` alone never passes. Hypothesis fuzzing plus known-malicious strings (`__import__`,
`9**9**9`, …) are in the test suite.

**Rewards (programs only).** correctness 1.0 · format 0.1 · calc consistency 0.1 · *calc correct against the gold
value* 0.2 · **verifiable process reward** 0.3 → 0.15 (fraction of the gold intermediate step values the completion
actually produces, with an anti-dump rule) · language fidelity 0.1 (≥80% of the reasoning in the question's script).
Correctness stays the largest single reward in every phase.

## 4. Method: VeRC-GRPO — a verifiable reverse curriculum

Our starting point is **IRIS** (Gupta et al., ACL 2026), which gave Hindi/Marathi maths models a *reverse
curriculum*: prompts include the first few gold solution steps and the model completes the rest, with less help over
time. Reading the IRIS code we found choices we did not want to copy: correctness that passes if the gold number
appears anywhere in the last 200 characters; a cosine-similarity reward that can outweigh correctness and rewards text
that *sounds* like the gold steps; a stage weight that depends on the rest of the batch; and a different system prompt
in RL than at inference.

**VeRC-GRPO** keeps the idea and makes every part checkable:

- Because our solutions are written by code, every step has an **exact value** — so prefixes are exact and the
  process reward is *verifiable* (did you produce 1,180.00?) instead of similarity-based.
- A **difficulty filter** samples the SFT model 8× per training problem. Of 1,200 problems, **113 were always solved
  (dropped), 483 sometimes, 604 never**. EMI and compound interest were *never* solved unguided — plain GRPO would
  get all-zero reward groups there. Those problems enter training *with the first gold steps as a prefix in the
  assistant turn* (same system prompt as everywhere), and the help is removed over three phases:
  **A** guided (30 steps) → **B** lightly guided (40) → **C** unguided (120), with 20% replay and ≥20% English prompts
  in every phase (IRIS's "English anchor").
- The curriculum is three plain AlignTune runs on one LoRA, so it survives Kaggle's 12-hour sessions.

**Related work.** LANG (hint-decay GRPO) shows the same intuition — hints that are withdrawn beat vanilla GRPO, hints
that stay hurt at test time; our phase C is that withdrawal. GanitLLM's language-consistency reward and curriculum
replay, Fin-R1's SFT → RL order for finance, and Multilingual Reasoning Gym's procedural parallel data all shaped the
design; the multilingual-verifier-bias study motivated our per-language verifier audit.

## 5. Training (AlignTune, free Kaggle T4s)

QLoRA 4-bit, LoRA r=32/α=64 on all linear layers (1.8% of the weights), fp16, Unsloth backend.

1. **Curriculum SFT** on code-written solutions with completion-only loss (we had to add it; see toolkit feedback).
2. **GRPO**, 8 generations per prompt, lr 5e-6, ~55–65 s/step on one T4. One finding worth sharing: under Unsloth's
   GRPO the KL reference was the *base* model (KL ≈ 1.0 at step 1), which would pull the policy away from SFT, so we
   used β = 0 (as in DAPO / Dr. GRPO).
3. **The forgetting check that changed our plan.** After SFT, GSM8K accuracy fell from 69.6% to 56.0% (English) and
   56.2% to 47.0% (Hindi). We tried to fix it (E3): one SFT stage on *all* finance tiers plus 1,000 CuratorKIT-curated
   GSM8K problems, then GRPO with 20% GSM8K prompts. GSM8K did not recover (§7) — but E3 fixed something else: the
   earlier SFT stage had never seen an EMI example, and with it the model's **EMI formula went from 0% to 94% correct**.

Model selection used a fresh 450-question `select` split (dev with 150 items was too noisy to separate checkpoints);
the test splits were run **once**, after the freeze.

Total compute: about 40 Kaggle T4 GPU-hours across one account; no paid GPU.

## 6. Results (frozen test splits, evaluated once)

All systems: greedy decoding, the **same system prompt and chat template**, scored with our verifier through the
**AuditKIT** harness (verifier metrics registered as AuditKIT scorers; paired bootstrap for every comparison).

| System | In-family accuracy (en / hi / hinglish) | Model + calculator* | Held-out families | Abstain recall | False abstain |
|---|---|---|---|---|---|
| Base Tiny Aya Global | 11.3% (11 / 16 / 7) | 12.4% | 11.3% | 8.8% | 0.9% |
| E1 curriculum SFT | 21.6% (21 / 23 / 21) | 84.9% | 9.3% | 91.2% | 0.2% |
| E2b RFT | 20.0% | 84.7% | 12.0% | 91.2% | 1.6% |
| E2 VeRC-GRPO (run 2) | 22.7% (22 / 23 / 23) | 84.9% | 10.7% | 95.1% | 0.9% |
| E3 SFT-3 | 20.0% | 98.9% | 18.7% | 87.3% | 0.0% |
| **Final: E3 + VeRC-GRPO** | **20.2%** (22 / 21 / 18) | **98.9%** | **18.0%** | **92.2%** | **0.2%** |

\* *Model + calculator*: the answer is the model's own `calc:` line executed in the sandbox. Test sizes:
in-family 450 (150 per language), held-out families 150, abstain 102.
The base model wrote a runnable `calc:` line in only 10 of 450 in-family answers; otherwise its boxed answer is
scored, so its 12.4% does not measure how well it knows the formulas. In-family questions use new numbers in the
same templates as the training data; the held-out families use templates never seen in training.

**Final vs base (AuditKIT paired bootstrap):** in-family **+8.9 pts** (p<0.001) · model + calculator **+86.4 pts**
(p<0.001) · held-out families **+6.7 pts** (p=0.04) · abstain recall **+83.3 pts** (p<0.001).

**The three claims.**
1. *Correct:* better than base in all three languages and on two problem types it never saw — but in absolute terms
   boxed accuracy is 20%.
2. *Checkable:* the model writes the right formula for **98.9%** of in-family questions. Executing it gives the right
   answer — the checkability is what makes the model useful.
3. *Honest:* it abstains on 92% of questions with a missing number, versus 9% for the base model, while wrongly
   abstaining on only 0.2% of answerable ones. The base model typically assumes a value — e.g. *"As of June 2024, the
   standard GST rate is 18%"* — and computes a confident wrong bill.

**What reward training added, honestly.** On the test splits GRPO's gain over its SFT starting point is in
*abstention* (87.3% → 92.2%), not boxed accuracy (20.0% → 20.2%). On the `select` split GRPO run 2 beat SFT by
+2.9 pts (p=0.002), but that did not carry over to the in-family test, which contains no unanswerable items. RFT
(rejection-sampling fine-tuning) gave no gain: its accepted samples were dominated by the easy families.

**External, human-written questions.** On 500 BhashaBench-Finance quantitative MCQs (Indian finance-exam aptitude
questions, 250 English + 250 Hindi; answer counts if the boxed number matches the right option), every model scores
low: base 8.0%, SFT 12.8%, final 9.2%.

## 7. Failure analysis

We classified every error of the final model on the test splits:

| Split | Correct | Arithmetic slip (formula right) | Wrong formula | Wrong abstain / answered unanswerable |
|---|---|---|---|---|
| In-family (450) | 91 | **354** | 4 | 1 |
| Held-out families (150) | 27 | 27 | **95** | 1 |
| Abstain (102) | 94 | – | – | 8 |

- **Arithmetic slips dominate in-family.** Successive discounts, compound interest and EMI are *never* boxed
  correctly (0/63 each) although the formula is right in 60–63 of 63. Example (Hindi EMI demo preset): the model
  writes `calc: 3767000*(15/1200)*(1+(15/1200))**252/((1+(15/1200))**252-1)` — exactly right, 49,239.10 — and boxes
  234,040.65.
- **Held-out families fail on composition.** *Total loan interest* (EMI × months − principal) is wrong in 73/75: the
  model computes the EMI correctly and then subtracts the principal from *one* EMI —
  `calc: (372000*(13.5/1200))*(1+(13.5/1200))**348-372000` — never multiplying by the number of months.
  *Discount then GST* is solved by formula in 53/75.
- **Answered-unanswerable**: 8/102, typically filling a missing time period with 1 year (*"Total interest = 9704 × 1"*).
- **General maths regression.** GSM8K accuracy (250 items each) fell from 69.6% to 52.0% (English) and 56.2% to
  45.8% (Hindi). Our format makes answers about 3× shorter (165 vs 512 characters on our test, ~300 vs ~600 on
  GSM8K): less written-out reasoning, and a single composed formula is hard to get right for multi-step word
  problems. Mixing in GSM8K *in the same short format* did not help. Specialising the answer format bought
  checkability at the cost of general multi-step reasoning — the main trade-off of this project.

## 8. ROI

The deployment story the numbers support is **model + calculator**: a 3B model writes the formula, a 50-line sandbox
executes it.

- **Accuracy:** with the calculator, 98.9% on trained problem types and 27.3% on held-out ones.
- **Tokens:** answers average 165 characters vs 512 for the base model — about **3× fewer output tokens** per query.
- **Measured throughput** (one T4, 4-bit, plain HF `generate`, no vLLM; 96 `select` questions, ~520 input tokens):

  | | Output tokens / answer | Latency (batch 1) | Throughput (batch 16) |
  |---|---|---|---|
  | Final model | 71 | 9.8 s | 0.75 questions/s |
  | Base Tiny Aya | 191–203 | 14.4 s | 0.36 questions/s |

- **Cost per 1M queries/month.** Self-hosted = queries / throughput × GPU price; API = input tokens × input price +
  output tokens × output price. Prices are list prices checked on 12 Nov 2026: NVIDIA T4 on Google Cloud $0.35 per
  GPU-hour on-demand; GPT-5 mini $0.25 / $2.00 per 1M input / output tokens; Cohere Command A $2.50 / $10.00 (as
  listed by trackers citing Cohere's docs). API rows assume the same ~520-token prompt and a 200-token answer
  (1,000 tokens if the model spends hidden reasoning tokens).

  | Option | Per 1k queries | Per 1M queries / month |
  |---|---|---|
  | **Our final model, self-hosted on 1 T4** | **$0.13** | **~$130** (≈372 T4-hours; fits on one GPU running about half the month) |
  | Base Tiny Aya, self-hosted | $0.27 | ~$270 |
  | GPT-5 mini API | $0.53 – $2.13 | ~$530 – $2,130 |
  | Cohere Command A API | $3.30 – $11.30 | ~$3,300 – $11,300 |

  *Caveat:* we did not run a closed-model accuracy reference, so the API rows are a cost comparison, not a quality
  comparison. Our claim is narrower: a 3B model that writes a checkable formula, plus a 50-line sandbox, answers this
  task at 98.9% (in-family) for about a quarter of the cheapest API's cost, on hardware that stays in-house — useful
  where data cannot leave the premises (banks, NBFCs, government counters). vLLM batching would cut the self-hosted
  cost further; we did not measure it.
- **A bug the throughput run caught:** the loaded generation config's end-of-sequence id differed from Tiny Aya's
  end-of-turn token, so generation ran to the 400-token limit after every answer (scores unaffected; 10× slower).
  Passing the end-of-turn ids explicitly fixed it; all speed numbers above use the fix.

## 9. Limitations

- Boxed (mental-arithmetic) accuracy is low (20%); the reliable output is the formula. A ✅ calc check means the answer
  is *checkable and consistent*, not guaranteed right.
- Combined formulas outside the training families are mostly not inferred (held-out: 18% boxed, 27% with calculator).
- General-maths regression on GSM8K (§7); BhashaBench exam questions remain hard for every model.
- Template-generated questions; Hindi/Hinglish templates have not been natively reviewed.
- The verifier checks the final answer and the formula, not every intermediate sentence.
- Not financial advice. Adapters only (CC-BY-NC-4.0); no merged weights.

## 10. Deferred work

Ablations planned for the shortlist phase: vanilla GRPO with the same budget (E2v), no process reward, no language
reward, IRIS-style cosine reward; longer reasoning before the `calc:` line to recover general maths; tool-call
training so the model *uses* the calculator rather than being post-processed; more families (percent change, profit,
bill splitting).

## 11. Toolkits: what each did, and feedback

- **CuratorKIT** — curation of the GSM8K replay set with our verifier as the numeric gate, near-duplicate removal,
  provenance export.
- **AlignTune** — all SFT, RFT and GRPO training (Unsloth backend) on Kaggle T4s.
- **AuditKIT** — the evaluation harness: our verifier metrics as AuditKIT scorers over saved generations, paired
  bootstrap comparisons for every reported delta.

Issues we hit: custom TRL-native reward callables wrapped as per-sample
scorers; a dataset column named `answer` silently renamed before reaching rewards; non-configurable
`max_completion_length` in the Unsloth GRPO backend; no completion-only loss option for SFT; under Unsloth GRPO the KL
reference is the base model rather than the starting adapter.

## 12. Deployment

Gradio demo (`app/`): our model runs live; for each preset the base model's answer to the same prompt is shown side
by side; every `calc:` line is re-executed in the sandbox and, for presets, checked against the code-computed answer.
Presets include a Hindi EMI, a Hinglish GST bill, a held-out discount-then-GST question and a question with a missing
GST rate.

## Reproduce

`pip install -e ".[dev]" && pytest -q` (218 tests, incl. the verifier audit) · data:
`python -m indicfin.generation.build` · notebooks `notebooks/kaggle/` (guide: `notebooks/README.md`) (each a jupytext `.py` + `.ipynb`) ·
run log with every run, account and GPU-hour: `results/experiments.md` · final scoring:
`python scripts/score_final.py --outputs results/raw_outputs/final`.

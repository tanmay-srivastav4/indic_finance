# IndicFinance Reasoner: checkable Indian money maths from a 3B model with verifiable rewards

*Track 1 · Problem Statement 6 · Model: Cohere Labs Tiny Aya Global · Toolkits: CuratorKIT, AlignTune, AuditKIT*

Indian users ask everyday money questions — GST, discounts, interest, loan EMIs — in English, Hindi and Hinglish.
A small model that confidently invents a number is worse than none. We
post-trained **Tiny Aya Global (3.35B)** to answer such questions step by step, end every answer with a one-line
`calc:` formula that a sandbox re-executes, and reply `\boxed{INSUFFICIENT}` when a required number is missing.

**Data.** No open dataset covers this task, so we wrote a deterministic generator: 9 problem families (2 held out
for testing only), 3 languages with Indian number formats, code-computed solutions with the exact value of every
step, and ~15% unanswerable variants. **CuratorKIT** curated a general-maths replay set: GSM8K converted to our format
with our verifier as the numeric gate (5,574 of 7,473 kept), near-duplicate removal and provenance export.

**Rewards and verifier.** All rewards are programs: answer correctness, format, formula consistency and correctness
(an AST sandbox; the formula must use the question's numbers), a verifiable process reward for intermediate step
values, and language fidelity. The verifier passed a 399-case audit in all three languages with zero false positives
and zero false negatives.

**Method.** Curriculum SFT, then **VeRC-GRPO**, a verifiable version of IRIS's reverse curriculum: problems the SFT
model never solves (604 of 1,200, including all EMI and compound-interest problems) are given the first gold steps as
a prefix, removed over three phases (guided → lightly guided → unguided). All training ran in **AlignTune** on free
Kaggle T4s with QLoRA.

**Results.** Frozen test sets, evaluated once with the same prompt for every system, scored through **AuditKIT** with
paired bootstrap tests. Final model vs base:
- boxed-answer accuracy **11.3% → 20.2%** (all three languages; p<0.001), held-out problem types **11.3% → 18.0%**
  (p=0.04);
- the model's own formula gives the correct answer **12.4% → 98.9%** of the time;
- abstains on missing information **8.8% → 92.2%**, with 0.2% false abstentions.

The model learned *what to compute*; the 3B model's mental arithmetic is what still fails (354 of 359 in-family errors
have the right formula). Executing the `calc:` line — a 50-line sandbox — turns that into a reliable answer, and the
answers are about 3× shorter than the base model's. Self-hosted on one T4 it costs ~$130 per million queries (0.75
questions/s), versus ~$530+ for a small commercial API at list prices.

**What did not work, reported honestly.** On the test sets GRPO's gain over its SFT start is in abstention, not boxed
accuracy; rejection-sampling fine-tuning gave no gain. Specialising the answer format cost general maths (GSM8K
69.6% → 52.0% English, 56.2% → 45.8% Hindi), and mixing in GSM8K in the same short format did not recover it.
Combined formulas outside the training families (total loan interest) are mostly not inferred.

**Artifacts:** LoRA adapters (CC-BY-NC), dataset, demo, code and a full run log. Not financial advice.

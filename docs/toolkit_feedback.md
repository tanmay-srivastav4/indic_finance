# Toolkit feedback (spec 14)

Bugs / friction found while building IndicFinance Reasoner. Versions: aligntune 0.1.32, transformers 5.20.2,
trl 1.7.1, unsloth 2026.7.2, Kaggle T4. Each item gets a GitHub issue on Lexsi-Labs/* (links added when filed).

## AlignTune

1. **Custom TRL-native reward callables are wrapped as per-sample scorers.**
   `core/rl/reward_handler.py`: the `RewardBridge` docstring says "User-provided callables are treated as already
   TRL-native and are returned unchanged", but `build_trl_rewards` wraps every custom callable with
   `wrap_registry_reward`, which calls it once per completion as `fn(<text>, **row)`. A batch reward
   `fn(prompts, completions, **kw) -> list[float]` therefore receives a string and scalar columns.
   *Workaround:* per-sample adapters (`indicfin.rewards.aligntune_reward_specs`).
   *Suggestion:* pass callables with a `completions` parameter through unchanged (`is_batch_reward` already exists).

2. **A dataset column named `answer` is silently renamed before reaching rewards (GRPO).**
   The CuratorKIT canonicalisation in `DataManager` maps `answer` to its canonical fields (`reference`/`output`), so
   a reward reading `kwargs["answer"]` fails with `KeyError: 'answer'` mid-training (after model load + first
   generation). *Workaround:* name it `gold_answer`. *Suggestion:* with `KEEP_COLUMNS=True`, keep original columns
   verbatim, or log the renames at setup.

3. **`max_completion_length` is not configurable in the Unsloth GRPO backend.**
   `backends/unsloth/rl/grpo/grpo.py` sets `max_completion_length = int(max_seq_length * 0.4)` (prompt 60%).
   *Workaround:* `max_seq_length = desired_completion / 0.4` (320 -> 800). (The effective config did report 320, so
   the passthrough may also apply it; worth documenting which wins.)

4. **SFT with the Unsloth backend trains on the whole conversation.** `messages` are flattened to a `text` field with
   `apply_chat_template`; no option for completion-only loss was found (no `train_on_responses_only` /
   `assistant_only_loss` anywhere in the package). *Workaround:* wrap the inner trainer with Unsloth's
   `train_on_responses_only` (verified: 59/583 tokens trained = the assistant answer only).

5. **Import-order warning cannot be silenced by the user.** `aligntune._imports` warns "Unsloth should be imported
   before transformers" even when the notebook imports `unsloth` first, because AlignTune imports transformers itself.

6. **Unsloth GRPO uses the base model as the KL reference when continuing from a LoRA adapter.**
   Starting GRPO from our SFT adapter, the logged KL was ~1.0 at step 1 (it should be ~0 when the policy equals the
   reference). Plain TRL 1.7.1 copies a pre-trained adapter into a frozen "ref" adapter; under the Unsloth backend the
   reference behaves like adapters-disabled. *Workaround:* beta 0. *Suggestion:* document it, or create the ref
   adapter as TRL does.

## CuratorKIT

- `preprocessing_fn` returning a `DataSample` or `None` made it easy to plug in our own verifier as a numeric gate;
  rejections land in `rejected.jsonl` as `preprocessing_fn_returned_none` — a way to attach our own rejection reason
  would make the provenance more useful.

## AuditKIT

- `evaluate(..., model="precomputed")` + `@scorer(direction=...)` made our verifier a first-class metric with no
  model in the loop, and `compare(...).significance()` gave paired bootstrap p-values directly. The `Sample` class is
  exported from `auditkit` but not `auditkit.types` (we first looked there).

## Kaggle (environment, not a Lexsi toolkit)

- Kaggle Secrets are unreachable from kernels pushed with `kaggle kernels push`
  (`ConnectionError: Connection error trying to communicate with service`). Workaround: private dataset.
- Datasets auto-extract `.tar.gz` uploads, so code must glob for the extracted tree.

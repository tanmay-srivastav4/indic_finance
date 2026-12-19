# Notebook guide

Each folder in `kaggle/` is one experiment, numbered in the order it was run. Most of the logic lives in `src/indicfin/`, and the notebooks set it up and call it on Kaggle's T4 GPUs.

## Start here

These four lead to the final model:

| Notebook | What it does |
| :-- | :-- |
| [03_sft](kaggle/03_sft) | First fine-tuned model, trained from easy problems to hard ones |
| [04_difficulty](kaggle/04_difficulty) | Finds which problems that model can't solve, to plan the reinforcement learning |
| [12_e3](kaggle/12_e3) | **Trains the final model:** fine-tuning with general maths mixed in, then GRPO |
| [15_final](kaggle/15_final) | **Final evaluation** of six systems on the frozen test sets |

## Other training experiments

| Notebook | What it does | Outcome |
| :-- | :-- | :-- |
| [05_grpo](kaggle/05_grpo) | First GRPO run | Replaced by run 2 |
| [06_rft](kaggle/06_rft) | Fine-tunes on the model's own correct answers | No gain |
| [09_grpo_run2](kaggle/09_grpo_run2) | Second GRPO run, with more samples and a formula reward | Runner-up to the final model |
| [22_e4](kaggle/22_e4) | GRPO straight from the base model | Results not recorded yet |

## Evaluation

| Notebook | What it does |
| :-- | :-- |
| [07_baselines](kaggle/07_baselines) | Base model scores before training |
| [11_select](kaggle/11_select) | Compares earlier candidates on a separate selection set |
| [13_bbf](kaggle/13_bbf) | Downloads real finance exam questions from BhashaBench |
| [14_bbf_eval](kaggle/14_bbf_eval) | Scores earlier models on those questions |
| [17_throughput](kaggle/17_throughput) | Measures speed and cost per answer |
| [20_bench](kaggle/20_bench) | Runs 12 public maths benchmarks on the final model |
| [21_finance](kaggle/21_finance) | Runs public finance benchmarks (results not recorded yet) |
| [23_e4_eval](kaggle/23_e4_eval) | Compares E4 with the final and base models (results not recorded yet) |

## Publishing

| Notebook | What it does |
| :-- | :-- |
| [10_publish_data](kaggle/10_publish_data) | Uploads the dataset to Hugging Face |
| [16_release](kaggle/16_release) | Uploads the model cards and demo |

## Running one

Edit the `.py` file, which is the source. The `.ipynb` is generated from it. `scripts/kpush.sh` converts the notebook and sends it to Kaggle:

```bash
bash scripts/kpush.sh notebooks/kaggle/03_sft
```

The notebooks expect two private Kaggle datasets: one with this repo's code and data, and one with a Hugging Face token. Change the dataset names in each `kernel-metadata.json` to your own.

Missing numbers are one-time setup checks, uploads and debugging runs that were removed. They are still in the Git history.

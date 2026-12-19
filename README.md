# IndicFinance Reasoner

![Python](https://img.shields.io/badge/Python-3670A0?style=plastic&logo=python&logoColor=ffdd54) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=plastic&logo=pytorch&logoColor=white) ![Transformers](https://img.shields.io/badge/Transformers-B45309?style=plastic&logo=huggingface&logoColor=white)

A 3.35B language model trained to solve everyday Indian finance problems (GST, discounts, interest and loan EMIs) step by step in English, Hindi and Hinglish.

Its answers end with a formula that can be checked by running it. If a question leaves out a number it needs, the model is trained to say so instead of guessing.

[Model](https://huggingface.co/tanmay891/tiny-aya-indicfin-grpo-run3) · [Dataset](https://huggingface.co/datasets/tanmay891/indicfin-data) · [Article](docs/article.md) · [Experiment log](results/experiments.md)

## Example

> shirt ka price GST se pehle ₹1,13,964 hai. GST 28% hai toh final price kitna hoga?

```text
1. GST amount = 113964 × 28/100 = 31,680.72
2. Total price = 113964 + 31680.72 = 1,45,644.72
calc: 113964*(1+28/100)
\boxed{145644.72}
```

The model's mental arithmetic slipped, but its formula is right. Running the `calc:` line gives the correct answer, **₹1,45,873.92**. The base model answered ₹1,14,71,356.

## Results

Measured once on frozen test sets, with the same prompt for both models:

| Measure | Base model | This model |
| :-- | --: | --: |
| Correct answer without a calculator | 11.3% | **20.2%** |
| Correct answer with a calculator* | 12.4% | **98.9%** |
| Recognises that a number is missing | 8.8% | **92.2%** |
| New problem types, without a calculator | 11.3% | **18.0%** |
| New problem types, with a calculator* | 11.3% | **27.3%** |

\* The calculator runs the model's `calc:` formula. The base model rarely writes one that can be run (10 of 450 answers), so its own final answer is used instead. Its 12.4% therefore doesn't measure how well it knows the formulas.

The main test uses new numbers in the same question templates as the training data, so 98.9% shows how well the model learned those problem types. The new problem types show how well it generalises.

The model learned what to calculate, but not reliable arithmetic: on the main test set, 354 of its 359 wrong answers had the right formula. [All systems and breakdowns](results/metrics/final.md)

## How it works

1. **Generate:** code writes the problems and exact solutions for 9 problem types in 3 languages. About 15% of training questions are missing a number on purpose.
2. **Fine-tune:** the base model, [Tiny Aya Global](https://huggingface.co/CohereLabs/tiny-aya-global), learns the answer format, from easy problems to hard ones.
3. **Reinforce:** GRPO rewards correct answers, valid formulas and correct steps. Problems the model can't solve start with part of the solution filled in, and that help is removed in stages.
4. **Verify:** one program checks the answers in both training and evaluation, so no other language model acts as a judge. It made no errors on 399 hand-designed test cases across the three languages.

The staged approach builds on [IRIS](https://arxiv.org/abs/2604.24114) (Gupta et al., 2026). All training ran on free Kaggle T4 GPUs.

## Quick start

Requires Python 3.11 or later. The tests and data generator need no GPU.

```bash
git clone https://github.com/tanmay-srivastav4/indic_finance.git
cd indic_finance
pip install -e ".[dev]"
pytest -q
python -m indicfin.generation.build
```

The last command writes all the data splits to `data/`.

To recompute the final results from the saved model outputs, after building the data:

```bash
pip install -e ".[eval]"
python scripts/score_final.py --outputs results/raw_outputs/final --out data/final.json
```

The BhashaBench column is skipped unless you download those questions with `notebooks/kaggle/13_bbf`.

To run the demo, request access to [Tiny Aya Global](https://huggingface.co/CohereLabs/tiny-aya-global), set `HF_TOKEN`, then:

```bash
pip install -r app/requirements.txt
python app/app.py
```

Training runs as Kaggle notebooks. The [notebook guide](notebooks/README.md) shows which ones produced the final model.

## Limitations

- **Use the formula, not the boxed number.** Without a calculator, only about 1 in 5 answers is right.
- **General maths got worse.** GSM8K accuracy fell from 69.6% to 52.0% in English and from 56.2% to 45.8% in Hindi. Scores on 12 public benchmarks are in [benchmarks.csv](results/metrics/benchmarks.csv).
- **New combinations are hard.** On problem types it never trained on, running the formula gives the right answer only 27.3% of the time.
- **Questions come from templates,** and native speakers haven't reviewed the Hindi and Hinglish ones.

This is a research prototype, not financial advice.

## Project structure

```text
src/indicfin/    Data generation, verifier, rewards, training and evaluation
configs/         Data and training settings
notebooks/       Kaggle notebooks for each experiment
scripts/         Scoring and Kaggle helpers
results/         Metrics, raw outputs and experiment log
app/             Gradio demo
model_cards/     Model cards for the published adapters
docs/            Full write-up of the method and results
tests/           Test suite
```

## Acknowledgements

Built for the Lexsi AI Safety & Alignment Hackathon (Lexsi Labs, Cohere Labs and Hugging Face), using CuratorKIT for data curation, AlignTune for training and AuditKIT for evaluation.

The published adapters are licensed CC-BY-NC-4.0, following the base model. AlignTune's Unsloth backend includes AGPL components.

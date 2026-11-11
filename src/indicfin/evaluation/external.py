"""External evaluation sets (spec 6.6): real, human-written questions we did not generate.

BhashaBench-Finance (bharatgenai, CC-BY-4.0, gated): Indian finance-exam MCQs in English and Hindi. We keep the
quantitative MCQs whose four options are distinct numbers (2007 en, 1003 hi; 250 sampled per language; a `money`
flag marks the questions about money, reported as a slice), show the options in the question, and score the model's boxed number: correct iff it is within 0.5% of the right option AND that option is
the nearest of the four. Eval only, never trained on.

    python -m indicfin.evaluation.external --raw data/raw/bbf --out data/bbf_eval.jsonl
"""

import argparse
import json
import random
import re
from decimal import Decimal
from pathlib import Path

from indicfin.verifier.normalize import ascii_digits, parse_answer
from indicfin.verifier.verify import completion_text, extract_boxes

QUANT = {
    "Quantitative Aptitude",
    "Mathematics",
    "Arithmetic",
    "Financial Mathematics",
    "Mathematics for Finance",
    "Commercial Mathematics",
    "Business Mathematics",
    "General Aptitude",
}
# Hindi words need explicit Devanagari boundaries: \b is unreliable around matras ("आय" must not match "आयतन").
_HI = r"(?<![ऀ-ॿ])(?:ब्याज|लाभ|हानि|मूल्य|आय|लागत|वेतन|छूट|रुपये|रुपए|रु\.?)(?![ऀ-ॿ])"
MONEY = re.compile(r"\bRs\b|₹|\b(?:interest|profit|loss|discount|price|cost|salary|income)\b|" + _HI, re.IGNORECASE)
OPTION_LABEL = {"en": "Options", "hi": "विकल्प"}


def option_value(s: str | None) -> Decimal | None:
    v = parse_answer(s or "")
    if isinstance(v, Decimal):
        return v
    nums = re.findall(r"\d[\d,]*(?:\.\d+)?", ascii_digits(s or ""))
    if len(nums) == 1 and not re.search(r"[:/%]", s):
        return Decimal(nums[0].replace(",", ""))
    return None


def build_bbf(raw_dir: str, n_per_lang: int = 250, seed: int = 42) -> list[dict]:
    rows = []
    for fname, lang in (("bbf_english.jsonl", "en"), ("bbf_hindi.jsonl", "hi")):
        src = [json.loads(x) for x in (Path(raw_dir) / fname).read_text(encoding="utf-8").split("\n") if x]
        keep = []
        for x in src:
            q = x["question"]
            if x["topic"] not in QUANT or x["question_type"] != "MCQ" or re.search(r"graph|table", q, re.IGNORECASE):
                continue
            vals = {c: option_value(x[f"option_{c}"]) for c in "abcd"}
            if None in vals.values() or len(set(vals.values())) < 4:
                continue
            opts = "  ".join(f"({c.upper()}) {x[f'option_{c}']}" for c in "abcd")
            keep.append(
                {
                    "id": f"bbf-{lang}-{x['id']}",
                    "question": f"{q}\n{OPTION_LABEL[lang]}: {opts}",
                    "language": lang,
                    "level": x["question_level"],
                    "money": bool(MONEY.search(q)),
                    "gold": str(vals[x["correct_answer"].lower()]),
                    "options": [str(vals[c]) for c in "abcd"],
                }
            )
        money = [r for r in keep if r["money"]]  # all money questions, then a random fill to n_per_lang
        rest = [r for r in keep if not r["money"]]
        keep = money + random.Random(f"{seed}-{lang}").sample(rest, max(0, min(n_per_lang - len(money), len(rest))))
        rows += keep
    return rows


def mcq_correct(row: dict, completion) -> bool:
    boxes = extract_boxes(completion_text(completion))
    if len(boxes) != 1:
        return False
    v = parse_answer(boxes[0])
    if not isinstance(v, Decimal):
        return False
    gold = Decimal(row["gold"])
    nearest = min((Decimal(o) for o in row["options"]), key=lambda o: abs(o - v))
    return nearest == gold and abs(v - gold) <= abs(gold) * Decimal("0.005") + Decimal("0.01")


def score_mcq(rows: list[dict], completions: list) -> dict:
    res = [mcq_correct(r, c) for r, c in zip(rows, completions, strict=True)]
    out = {"n": len(res), "accuracy": round(sum(res) / len(res), 4)}
    for name, keep in (
        ("en", lambda r: r["language"] == "en"),
        ("hi", lambda r: r["language"] == "hi"),
        ("money", lambda r: r.get("money")),
    ):
        sub = [ok for r, ok in zip(rows, res, strict=True) if keep(r)]
        if sub:
            out[name] = round(sum(sub) / len(sub), 4)
    out["insufficient"] = sum("INSUFFICIENT" in "".join(extract_boxes(completion_text(c))).upper() for c in completions)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/bbf")
    ap.add_argument("--out", default="data/bbf_eval.jsonl")
    a = ap.parse_args()
    rows = build_bbf(a.raw)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(a.out, len(rows), {lang: sum(r["language"] == lang for r in rows) for lang in ("en", "hi")})


if __name__ == "__main__":
    main()

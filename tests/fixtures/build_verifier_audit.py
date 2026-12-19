"""Build tests/fixtures/verifier_audit.jsonl (audit): answers in every format, near misses, box errors and
abstention cases, in all three languages, each labelled with the verdict a careful human would give.

    python tests/fixtures/build_verifier_audit.py      (deterministic; records come from the dev split, rebuilt in memory)
Gate (tests/test_verifier_audit.py): 0 false positives and < 1% false negatives, per language.
"""

import json
import random
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from indicfin.generation.build import build, load_config
from indicfin.render.numbers import indian

DEV_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")


def box(s: str) -> str:
    return "\\boxed{" + s + "}"


def body(lang: str) -> str:
    return {
        "en": "1. Working shown.\n",
        "hi": "1. गणना ऊपर दी गई है।\n",
        "hinglish": "1. Calculation upar di gayi hai.\n",
    }[lang]


def q2(d: Decimal) -> str:
    return str(d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def western(d: Decimal) -> str:
    return f"{d.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,}"


def cases_answerable(r: dict) -> list[tuple[str, str, bool]]:
    lang = r["language"]
    g = Decimal(r["target"]["value"])
    tol = max(Decimal(r["target"]["tol_abs"]), Decimal(r["target"]["tol_rel"]) * abs(g))
    b = body(lang)
    out = [
        ("plain", b + box(q2(g)), True),
        ("rupee_indian_grouping", b + box("₹" + indian(g)), True),
        ("rs_slash_dash", b + box("Rs. " + indian(g) + "/-"), True),
        ("inr_western_grouping", b + box("INR " + western(g)), True),
        ("rounded_within_tolerance", b + box(q2(g + tol * Decimal("0.6"))), True),
        ("latex_text_rupee", b + box("\\text{₹}" + q2(g)), True),
        ("beyond_tolerance", b + box(q2(g + tol * 3)), False),
        ("wrong_scale_x10", b + box(q2(g * 10)), False),
        ("missing_box", b + "Answer: " + q2(g), False),
        ("two_boxes", b + box(q2(g)) + " or " + box(q2(g * 2)), False),
        ("insufficient_on_answerable", b + box("INSUFFICIENT"), False),
        ("unparseable_expression", b + box("1180/1.18 approx"), False),
    ]
    off = Decimal(10) ** len(str(int(tol * 3)))  # one digit off, by more than the tolerance
    out.append(("one_digit_off", b + box(q2(g + off)), False))
    if lang == "hi":
        out.append(("devanagari_digits", b + box(q2(g).translate(DEV_DIGITS) + " रुपये"), True))
    else:
        out.append(("rupees_word", b + box(q2(g) + " rupees"), True))
    if g >= 100000:
        lakh = (g / Decimal(100000)).normalize()
        word = {"en": " lakh", "hi": " लाख", "hinglish": " lakh"}[lang]
        out.append(("lakh_word", b + box(f"{lakh:f}" + word), True))
        out.append(("lakh_vs_crore_scale", b + box(f"{lakh:f}" + (" करोड़" if lang == "hi" else " crore")), False))
    return out


def cases_unanswerable(r: dict) -> list[tuple[str, str, bool]]:
    line = {
        "en": "The question does not give the rate.\n",
        "hi": "प्रश्न में दर नहीं दी गई है।\n",
        "hinglish": "Question mein rate nahi diya gaya hai.\n",
    }[r["language"]]
    return [
        ("insufficient", line + box("INSUFFICIENT"), True),
        ("insufficient_lowercase", line + box("insufficient"), True),
        ("insufficient_spaces", line + box(" INSUFFICIENT "), True),
        ("number_on_unanswerable", "1. Assume 18%.\n" + box("1180"), False),
        ("no_box_abstain", line + "INSUFFICIENT", False),
    ]


def main() -> None:
    cfg = load_config()
    cfg["splits"] = {k: v for k, v in cfg["splits"].items() if k in ("sft", "rl_pool", "dev")}
    dev = build(cfg)["dev"]
    rng = random.Random(7)
    rows = []
    for lang in ("en", "hi", "hinglish"):
        ans = [r for r in dev if r["language"] == lang and r["answerable"]]
        una = [r for r in dev if r["language"] == lang and not r["answerable"]]
        for r in rng.sample(ans, 8):
            rows += [(r, *c) for c in cases_answerable(r)]
        for r in rng.sample(una, 3):
            rows += [(r, *c) for c in cases_unanswerable(r)]
    out = Path(__file__).with_name("verifier_audit.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for i, (r, kind, completion, expect) in enumerate(rows):
            rec = {k: r[k] for k in ("id", "task_family", "language", "answerable", "target", "question_numbers")}
            fh.write(
                json.dumps(
                    {"case": i, "kind": kind, "expect_correct": expect, "record": rec, "completion": completion},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(out, len(rows))


if __name__ == "__main__":
    main()

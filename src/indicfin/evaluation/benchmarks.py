"""Public maths benchmark suite: same prompt, decoding and scoring for every system (base, SFT, GRPO).

Loading needs `datasets` (Kaggle); scoring needs `math-verify` for the competition sets. Numeric sets (GSM8K-style)
compare the final number: the last \\boxed{} if present, else the last number in the answer ("flexible extract", as
in lm-eval-harness), relative tolerance 1e-4. Competition sets (MATH-500, Minerva, OlympiadBench, AMC, AIME) use
Hugging Face's Math-Verify for symbolic equivalence of the last boxed answer.
"""

import re
from decimal import Decimal, InvalidOperation

from indicfin.verifier.normalize import ascii_digits
from indicfin.verifier.verify import extract_boxes

GENERAL_SYSTEM = "Solve the problem step by step. End with the final answer in \\boxed{}."
MGSM_LANGS = ["bn", "de", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"]  # the 10 non-English languages
# benchmark -> (kind, max_new_tokens)
SPEC = {
    "GSM8K": ("number", 512),
    "MATH-500": ("math", 1024),
    "MGSM (10 langs)": ("number", 512),
    "SVAMP": ("number", 512),
    "ASDiv": ("number", 512),
    "GSM-Hard": ("number", 512),
    "GSM-Plus": ("number", 512),
    "Minerva Math": ("math", 1024),
    "OlympiadBench": ("math", 1024),
    "AMC 2023": ("math", 1024),
    "AIME 2024": ("math", 1024),
    "AIME 2025": ("math", 1024),
}


def _num(s) -> Decimal | None:
    s = ascii_digits(str(s)).replace(",", "").replace("$", "").strip()
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    try:
        return Decimal(s) if m else None
    except InvalidOperation:
        return None


def load(name: str) -> list[dict]:
    """Rows: {id, bench, question, gold, kind}. Filters keep only items with one checkable answer (stated in the table)."""
    from datasets import load_dataset

    kind = SPEC[name][0]
    rows = []

    def add(i, q, g, sub=""):
        rows.append(
            {"id": f"{name}-{sub}{i}", "bench": name, "question": q.strip(), "gold": str(g).strip(), "kind": kind}
        )

    if name == "GSM8K":
        for i, x in enumerate(load_dataset("openai/gsm8k", "main", split="test")):
            add(i, x["question"], x["answer"].split("####")[-1].replace(",", ""))
    elif name == "MATH-500":
        for i, x in enumerate(load_dataset("HuggingFaceH4/MATH-500", split="test")):
            add(i, x["problem"], x["answer"])
    elif name == "MGSM (10 langs)":
        for lang in MGSM_LANGS:
            for i, x in enumerate(load_dataset("juletxara/mgsm", lang, split="test")):
                add(i, x["question"], x["answer_number"], f"{lang}-")
    elif name == "SVAMP":
        for i, x in enumerate(load_dataset("ChilleD/SVAMP", split="test")):
            add(i, x["Body"].strip() + " " + x["Question"].strip(), x["Answer"])
    elif name == "ASDiv":
        for i, x in enumerate(load_dataset("EleutherAI/asdiv", split="validation")):
            g = re.sub(r"\s*\(.*\)\s*$", "", x["answer"])  # "9 (apples)" -> "9"; non-numeric answers dropped
            if _num(g) is not None:
                add(i, x["body"].strip() + " " + x["question"].strip(), g)
    elif name == "GSM-Hard":
        for i, x in enumerate(load_dataset("reasoning-machines/gsm-hard", split="train")):
            add(i, x["input"], x["target"])
    elif name == "GSM-Plus":
        for i, x in enumerate(load_dataset("qintongli/GSM-Plus", split="testmini")):
            if x["perturbation_type"] != "critical thinking" and _num(x["answer"]) is not None:
                add(i, x["question"], x["answer"])
    elif name == "Minerva Math":
        for i, x in enumerate(load_dataset("math-ai/minervamath", split="test")):
            add(i, x["question"], x["answer"])
    elif name == "OlympiadBench":
        for i, x in enumerate(load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")):
            fa = x["final_answer"] or []
            if len(fa) == 1:  # single final answer only
                add(i, x["question"], fa[0].strip("$ "))
    elif name == "AMC 2023":
        for i, x in enumerate(load_dataset("math-ai/amc23", split="test")):
            add(i, x["question"], x["answer"])
    elif name == "AIME 2024":
        for i, x in enumerate(load_dataset("HuggingFaceH4/aime_2024", split="train")):
            add(i, x["problem"], x["answer"])
    elif name == "AIME 2025":
        for i, x in enumerate(load_dataset("yentinglin/aime_2025", split="train")):
            add(i, x["problem"], x["answer"])
    return rows


def final_number(text: str) -> Decimal | None:
    boxes = extract_boxes(text)
    if boxes:
        v = _num(re.sub(r"\\[a-z]+\{([^{}]*)\}", r"\1", boxes[-1]).replace("\\", "").replace("{", "").replace("}", ""))
        if v is not None:
            return v
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", ascii_digits(text))
    return _num(nums[-1]) if nums else None


def correct(row: dict, output: str) -> bool:
    if row["kind"] == "number":
        pred, gold = final_number(output), _num(row["gold"])
        if pred is None or gold is None:
            return False
        return abs(pred - gold) <= max(Decimal("1e-6"), abs(gold) * Decimal("1e-4"))
    from math_verify import parse, verify

    def p(x):  # timeouts off: Math-Verify's timeout uses signals / processes (fails on Windows, in threads)
        return parse(x, parsing_timeout=None)

    boxes = extract_boxes(output)
    pred = p("$" + boxes[-1] + "$") if boxes else p(output)
    return bool(verify(p("$" + row["gold"] + "$"), pred, timeout_seconds=None))

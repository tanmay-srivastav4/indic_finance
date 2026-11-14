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
    # finance (real documents / exams): numeric answers, relative tolerance 1%, percent <-> fraction accepted
    "FinQA": ("fin", 512),
    "ConvFinQA": ("fin", 512),
    "BhashaBench-Finance (en)": ("mcq", 512),
    "BhashaBench-Finance (hi)": ("mcq", 512),
    # Indian-language maths (Sarvam's GSM8K-Indic): Hindi, and romanised Hindi (~ Hinglish)
    "GSM8K-Indic (hi)": ("number", 512),
    "GSM8K-Indic (hi_roman)": ("number", 512),
}
# FinQA ships a loading script that newer `datasets` refuses; read the Hub's auto-converted Parquet copy.
_PARQUET = "hf://datasets/{}@refs%2Fconvert%2Fparquet/default/{}/0000.parquet"
FIN_SYSTEM = (
    "Solve the problem step by step using the given context. End with the final answer as a single number in \\boxed{}."
)


def _table(t) -> str:
    """FinQA tables come as a stringified list of rows; render as pipe-separated lines."""
    import ast

    try:
        rows = ast.literal_eval(t) if isinstance(t, str) else t
        return "\n".join(" | ".join(str(c) for c in r) for r in rows)
    except (ValueError, SyntaxError):
        return str(t)


def _join(x) -> str:
    import ast

    try:
        v = ast.literal_eval(x) if isinstance(x, str) else x
        return str(v) if isinstance(v, str) else " ".join(str(s) for s in v)  # list or array of sentences
    except (ValueError, SyntaxError, TypeError):
        return str(x)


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
    elif name == "FinQA":
        for i, x in enumerate(
            load_dataset("parquet", data_files=_PARQUET.format("dreamerdeo/finqa", "test"), split="train")
        ):
            g = str(x["answer"]).replace("%", "").replace("$", "").replace(",", "").strip()
            if _num(g) is not None:  # numeric answers only (drops yes/no)
                ctx = f"{_join(x['pre_text'])}\n\nTable:\n{_table(x['table'])}\n\n{_join(x['post_text'])}"
                add(i, f"Context:\n{ctx}\n\nQuestion: {x['question']}", g)
    elif name == "ConvFinQA":
        for i, x in enumerate(
            load_dataset("parquet", data_files=_PARQUET.format("ChanceFocus/flare-convfinqa", "test"), split="train")
        ):
            g = str(x["answer"]).replace("%", "").replace(",", "").strip()
            if _num(g) is not None:
                add(i, x["query"], g)
    elif name.startswith("GSM8K-Indic"):
        cfg = name[name.index("(") + 1 : -1]
        for i, x in enumerate(load_dataset("sarvamai/gsm8k-indic", cfg, split="test")):
            add(i, x["question"], x["answer"].split("####")[-1].replace(",", ""), f"{cfg}-")
    elif name.startswith("BhashaBench-Finance"):
        import glob
        import json
        from pathlib import Path

        lang = "hi" if name.endswith("(hi)") else "en"
        path = glob.glob("/kaggle/input/**/bbf_full.jsonl", recursive=True)[0]
        for x in (json.loads(s) for s in Path(path).read_text(encoding="utf-8").split("\n") if s):
            if x["language"] == lang:
                rows.append({**x, "bench": name, "kind": "mcq"})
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
    if row["kind"] == "mcq":
        from indicfin.evaluation.external import mcq_correct

        return mcq_correct(row, output)
    if row["kind"] == "fin":  # FinQA-style: 1% relative tolerance; 14.1 (%) and 0.141 both accepted
        pred, gold = final_number(output), _num(row["gold"])
        if pred is None or gold is None:
            return False
        tol = max(Decimal("0.01"), abs(gold) * Decimal("0.01"))
        return any(abs(pred * k - gold) <= tol for k in (Decimal(1), Decimal(100), Decimal("0.01")))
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

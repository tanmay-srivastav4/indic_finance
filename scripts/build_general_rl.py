"""General-maths GRPO prompts for E4 (GRPO from base): GSM8K train (English) + GSM8K-Hindi train (IndicTrans2 MT).

Records use reward profile "general": rewarded only for correctness, format and language (no calc-line or step-value
rewards), and prompted with the neutral benchmark prompt, so the model keeps its own reasoning style on general maths.
A Hindi item is kept only when its "####" answer equals the English original's (translation cannot corrupt the gold).

    python scripts/build_general_rl.py   ->  data/general_rl.jsonl
"""

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path


def gold(ans: str) -> str | None:
    if "####" not in ans:
        return None
    g = ans.split("####")[-1].strip().replace(",", "")
    try:
        return str(Decimal(g))
    except InvalidOperation:
        return None


def rec(i: int, lang: str, q: str, g: str) -> dict:
    return {
        "id": f"gen-{lang}-{i:05d}",
        "task_family": "general",
        "profile": "general",
        "language": lang,
        "question": q.strip(),
        "answerable": True,
        "solution": "",
        "steps": [],
        "question_numbers": [],
        "target": {"type": "number", "value": g, "tol_abs": "0.01", "tol_rel": "0"},
    }


def main() -> None:
    en = [json.loads(x) for x in Path("data/raw/gsm8k_train.jsonl").read_text(encoding="utf-8").split("\n") if x]
    hi = [json.loads(x) for x in Path("data/raw/gsm8k_hindi_train.jsonl").read_text(encoding="utf-8").split("\n") if x]
    out = [rec(i, "en", x["question"], g) for i, x in enumerate(en) if (g := gold(x["answer"]))]
    kept = 0
    for i, (x, e) in enumerate(zip(hi, en, strict=True)):
        gh, ge = gold(x["answer"]), gold(e["answer"])
        if gh and gh == ge:
            out.append(rec(i, "hi", x["question"], gh))
            kept += 1
    Path("data/general_rl.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8"
    )
    print(len(out), "records;", kept, "Hindi kept of", len(hi))


if __name__ == "__main__":
    main()

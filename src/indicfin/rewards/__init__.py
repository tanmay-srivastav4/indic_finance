"""VeRC-GRPO reward callables (spec 7.4). TRL signature: fn(prompts, completions, **columns) -> list[float].

Columns (one list entry per completion): gold_answer, answerable, tol_abs, tol_rel, question_numbers, language,
expected_values, n_expected_steps, guidance. Only the completion is scored (a guided prefix lives in the prompt).
Rewards are unweighted here; weights live in configs/grpo.yaml.
"""

import re
import unicodedata
from collections.abc import Mapping
from decimal import Decimal

from indicfin.calc.sandbox import calc_ok
from indicfin.verifier.normalize import parse_answer
from indicfin.verifier.verify import completion_text, extract_boxes, question_numbers, verify

ACRONYMS = re.compile(r"\b(?:GST|EMI|MRP|FD|TV|INR|Rs|p\.a)\b", re.IGNORECASE)
SMALL = Decimal(100)  # below this, a step value is a rate/factor/count: compare relatively, not in rupees
SMALL_REL = Decimal("0.005")


def columns(record: Mapping, n_given: int = 0) -> dict:
    """Dataset columns for one prompt; n_given = number of gold steps already in the prompt prefix."""
    steps = record.get("steps", [])
    return {
        "gold_answer": record["target"]["value"],  # not "answer": AlignTune's CuratorKIT step renames that column
        "answerable": record["answerable"],
        "tol_abs": record["target"]["tol_abs"],
        "tol_rel": record["target"]["tol_rel"],
        "question_numbers": record["question_numbers"],
        "language": record["language"],
        "expected_values": [s["value"] for s in steps[n_given:-1]],  # intermediates still to produce
        "n_expected_steps": max(len(steps) - n_given, 0),
        "guidance": n_given,
        "profile": record.get("profile", "finance"),  # "general": correctness/format/language only (E4)
    }


def _record(kw: dict, i: int) -> dict:
    return {
        "answerable": kw["answerable"][i],
        "target": {"value": kw["gold_answer"][i], "tol_abs": kw["tol_abs"][i], "tol_rel": kw["tol_rel"][i]},
        "question_numbers": kw["question_numbers"][i],
    }


def _general(kw: dict, i: int) -> bool:
    return kw.get("profile", ["finance"] * (i + 1))[i] == "general"


def _verified(completions, kw):
    return [verify(_record(kw, i), c) for i, c in enumerate(completions)]


def correctness_reward(prompts, completions, **kw) -> list[float]:
    return [float(v.correct) for v in _verified(completions, kw)]


def format_reward(prompts, completions, **kw) -> list[float]:
    return [float(v.valid_format) for v in _verified(completions, kw)]


def calc_reward(prompts, completions, **kw) -> list[float]:
    return [0.0 if _general(kw, i) else float(v.calc_ok is True) for i, v in enumerate(_verified(completions, kw))]


def calc_correct_reward(prompts, completions, **kw) -> list[float]:
    """1.0 if the calc line passes the anti-gaming rule against the GOLD value (right formula even when the boxed
    mental arithmetic is off); 0 for unanswerable. Added in E2-run2: SFT dev showed 84% right formulas, 18% right boxes."""
    out = []
    for i, c in enumerate(completions):
        r = _record(kw, i)
        if not r["answerable"] or _general(kw, i):
            out.append(0.0)
            continue
        t = r["target"]
        ok = calc_ok(
            completion_text(c),
            question_numbers(r),
            Decimal(str(t["value"])),
            Decimal(str(t["tol_abs"])),
            Decimal(str(t["tol_rel"])),
        )
        out.append(float(ok))
    return out


def _close(x: Decimal, gold: Decimal, tol_abs: Decimal, tol_rel: Decimal) -> bool:
    if abs(gold) < SMALL:
        return abs(x - gold) <= SMALL_REL * abs(gold)
    return abs(x - gold) <= max(tol_abs, tol_rel * abs(gold))


def _rhs_values(text: str) -> list[Decimal]:
    """Numbers that appear as a full right-hand side of '=' ("x = 2500 × 0.18 = 450" -> [450])."""
    out = []
    for seg in text.split("=")[1:]:
        seg = seg.split("\n")[0].strip().rstrip(".।")
        v = parse_answer(seg)
        if isinstance(v, Decimal):
            out.append(v)
    return out


def process_reward(prompts, completions, **kw) -> list[float]:
    """Fraction of gold intermediate values the completion actually computes (verifiable, replaces IRIS cosine)."""
    out = []
    for i, c in enumerate(completions):
        text = completion_text(c)
        expected = [Decimal(str(v)) for v in kw["expected_values"][i]]
        if not kw["answerable"][i] or _general(kw, i) or not expected or len(extract_boxes(text)) != 1:
            out.append(0.0)
            continue
        if text.count("=") > 2 * int(kw["n_expected_steps"][i]) + 2:  # anti-dump: listing numbers earns nothing
            out.append(0.0)
            continue
        ta, tr = Decimal(str(kw["tol_abs"][i])), Decimal(str(kw["tol_rel"][i]))
        got = _rhs_values(text)
        out.append(sum(any(_close(g, e, ta, tr) for g in got) for e in expected) / len(expected))
    return out


def _reasoning(text: str) -> str:
    """Reasoning text only: calc lines (incl. the 'calc:' label) and boxes removed."""
    text = re.sub(r"^\s*calc:.*$", " ", text, flags=re.IGNORECASE | re.MULTILINE)
    return re.sub(r"\\boxed\s*\{(?:[^{}]|\{[^{}]*\})*\}", " ", text)


def _letters(text: str) -> tuple[int, int]:
    deva = sum(1 for ch in text if "\u0900" <= ch <= "\u097f" and unicodedata.category(ch)[0] in "LM")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return deva, latin


def script_share(text: str, lang: str) -> float:
    """Share of letters (incl. Devanagari vowel signs) in the expected script. Common acronyms (GST, EMI...) are
    ignored, unless they are the only words (e.g. a short continuation "3. EMI = ..."), then they count."""
    deva, latin = _letters(ACRONYMS.sub(" ", text))
    if deva + latin == 0:
        deva, latin = _letters(text)
    if deva + latin == 0:
        return 0.0
    return (deva if lang == "hi" else latin) / (deva + latin)


def language_reward(prompts, completions, **kw) -> list[float]:
    return [
        float(script_share(_reasoning(completion_text(c)), kw["language"][i]) >= 0.8) for i, c in enumerate(completions)
    ]


ALL_REWARDS = {
    f.__name__: f
    for f in (correctness_reward, format_reward, calc_reward, calc_correct_reward, process_reward, language_reward)
}


def _per_sample(fn):
    """AlignTune 0.1.32 wraps every custom reward as a per-sample scorer: it calls fn(<completion text>, **row)
    with that completion's dataset columns sliced to scalars. Adapt our batch rewards to that contract."""

    def per_sample(completion, **row) -> float:
        return fn(prompts=None, completions=[completion], **{k: [v] for k, v in row.items()})[0]

    per_sample.__name__ = fn.__name__
    return per_sample


def aligntune_reward_specs(weights: Mapping[str, float]) -> list[dict]:
    """`rewards=` argument for aligntune.create_rl_trainer, in the order/weights given (configs/grpo.yaml)."""
    return [
        {"type": "custom", "params": {"function": _per_sample(ALL_REWARDS[n])}, "weight": w} for n, w in weights.items()
    ]

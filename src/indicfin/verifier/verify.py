"""verify(record, completion): the single definition of "correct" (training reward AND eval metric, spec 7.1)."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from indicfin.calc.sandbox import calc_ok, extract_calc

from .normalize import INSUFFICIENT, parse_answer

_BOX = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")


@dataclass(frozen=True)
class VerifyResult:
    valid_format: bool
    correct: bool
    parsed: Decimal | str | None  # number, "INSUFFICIENT", or None
    expected: Decimal | str
    calc_ok: bool | None  # None when no calc line or unanswerable
    reason: str  # ok | no_box | multi_box | unparseable | wrong_value | wrong_abstain | false_abstain


def extract_boxes(text: str) -> list[str]:
    return _BOX.findall(text)


def completion_text(completion: str | Sequence[Mapping]) -> str:
    """Accept a plain string or a chat-message list (TRL conversational format); use the last assistant turn."""
    if isinstance(completion, str):
        return completion
    msgs = [m for m in completion if m.get("role") == "assistant"] or list(completion)
    return msgs[-1].get("content", "") if msgs else ""


def within(pred: Decimal, gold: Decimal, tol_abs: Decimal, tol_rel: Decimal) -> bool:
    return abs(pred - gold) <= max(tol_abs, tol_rel * abs(gold))


def question_numbers(record: Mapping) -> list[Decimal]:
    nums = record.get("question_numbers") or list(record.get("params", {}).values())
    return [Decimal(str(x)) for x in nums]


def verify(record: Mapping, completion: str | Sequence[Mapping]) -> VerifyResult:
    text = completion_text(completion)
    t = record["target"]
    tol_abs, tol_rel = Decimal(str(t["tol_abs"])), Decimal(str(t["tol_rel"]))
    answerable = bool(record["answerable"])
    expected: Decimal | str = Decimal(str(t["value"])) if answerable else INSUFFICIENT

    def res(valid, correct, parsed, calc, reason):
        return VerifyResult(valid, correct, parsed, expected, calc, reason)

    boxes = extract_boxes(text)
    if len(boxes) != 1:
        return res(False, False, None, None, "no_box" if not boxes else "multi_box")
    parsed = parse_answer(boxes[0])
    if parsed is None:
        return res(False, False, None, None, "unparseable")
    if not answerable:
        return res(True, parsed == INSUFFICIENT, parsed, None, "ok" if parsed == INSUFFICIENT else "wrong_abstain")
    if parsed == INSUFFICIENT:
        return res(True, False, parsed, None, "false_abstain")
    calc = None if extract_calc(text) is None else calc_ok(text, question_numbers(record), parsed, tol_abs, tol_rel)
    ok = within(parsed, expected, tol_abs, tol_rel)
    return res(True, ok, parsed, calc, "ok" if ok else "wrong_value")

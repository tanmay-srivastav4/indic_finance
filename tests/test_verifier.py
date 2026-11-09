from decimal import Decimal as D

import pytest

from indicfin.verifier.normalize import parse_answer
from indicfin.verifier.verify import INSUFFICIENT, extract_boxes, verify

GST = {  # 2500 + 18% GST = 2950
    "answerable": True,
    "params": {"price": "2500", "rate": "18"},
    "target": {"type": "currency", "value": "2950.00", "tol_abs": "0.5", "tol_rel": "0.0005"},
}
UNANS = {
    "answerable": False,
    "params": {"P": "300000", "r": "10"},
    "target": {"type": "insufficient", "value": "INSUFFICIENT", "tol_abs": "1", "tol_rel": "0.001"},
}
GOOD = "1. GST = 2500 × 18/100 = 450\n2. Total = 2500 + 450 = 2,950\ncalc: 2500*(1+18/100)\n\\boxed{2950}"


@pytest.mark.parametrize(
    "s,v",
    [
        ("2950", "2950"),
        ("2,950", "2950"),
        ("₹2,950", "2950"),
        ("Rs. 2950/-", "2950"),
        ("INR 2950.00", "2950"),
        ("२,९५०", "2950"),
        ("रु. 2950", "2950"),
        ("2950 रुपये", "2950"),
        ("2950 rupees", "2950"),
        ("1,22,204.14", "122204.14"),
        ("2.5 lakh", "250000"),
        ("3 lac", "300000"),
        ("2 लाख", "200000"),
        ("1.2 crore", "12000000"),
        ("1 करोड़", "10000000"),
        ("5 cr", "50000000"),
        ("12 thousand", "12000"),
        ("12 हज़ार", "12000"),
        ("\\text{₹}2950", "2950"),
        ("\\$2950", "2950"),
        ("2950.5", "2950.5"),
    ],
)
def test_parse_numbers(s, v):
    assert parse_answer(s) == D(v)


@pytest.mark.parametrize("s", ["INSUFFICIENT", "insufficient", "\\text{INSUFFICIENT}", " Insufficient "])
def test_parse_insufficient(s):
    assert parse_answer(s) == INSUFFICIENT


@pytest.mark.parametrize("s", ["", "abc", "2950 or 3000", "2950, 3000", "x", "2 lakh 3"])
def test_parse_unparseable(s):
    assert parse_answer(s) is None


def test_extract_boxes_nested():
    assert extract_boxes("\\boxed{\\text{2950}}") == ["\\text{2950}"]
    assert extract_boxes("a \\boxed{1} b \\boxed{2}") == ["1", "2"]
    assert extract_boxes("none") == []


@pytest.mark.parametrize(
    "completion,correct,reason,calc",
    [
        (GOOD, True, "ok", True),
        ("calc: 2500*1.18\n\\boxed{₹2,950.20}", True, "ok", True),  # within ₹0.5
        ("calc: 2500*1.18\n\\boxed{2952}", False, "wrong_value", False),  # beyond max(0.5, 0.05%)=1.475
        ("calc: 2500*1.18\n\\boxed{29500}", False, "wrong_value", False),  # scale error
        ("\\boxed{2950}", True, "ok", None),  # no calc line
        ("calc: 2950\n\\boxed{2950}", True, "ok", False),  # bare-number calc never ok
        ("The answer is 2950", False, "no_box", None),
        ("\\boxed{2950} or \\boxed{3000}", False, "multi_box", None),
        ("\\boxed{2950}\\boxed{2950}", False, "multi_box", None),
        ("\\boxed{about two thousand}", False, "unparseable", None),
        ("Rate missing.\n\\boxed{INSUFFICIENT}", False, "false_abstain", None),
    ],
)
def test_verify_answerable(completion, correct, reason, calc):
    r = verify(GST, completion)
    assert (r.correct, r.reason, r.calc_ok) == (correct, reason, calc)
    assert r.valid_format == (reason in ("ok", "wrong_value", "false_abstain"))


@pytest.mark.parametrize(
    "completion,correct,reason",
    [
        ("Tenure is missing.\n\\boxed{INSUFFICIENT}", True, "ok"),
        ("\\boxed{insufficient}", True, "ok"),
        ("calc: 300000*10/100\n\\boxed{30000}", False, "wrong_abstain"),
        ("no box", False, "no_box"),
    ],
)
def test_verify_unanswerable(completion, correct, reason):
    r = verify(UNANS, completion)
    assert (r.correct, r.reason) == (correct, reason)
    assert r.calc_ok is None


def test_chat_message_completion():
    msgs = [{"role": "assistant", "content": GOOD}]
    assert verify(GST, msgs).correct
    assert verify(GST, [{"role": "user", "content": "q"}] + msgs).correct

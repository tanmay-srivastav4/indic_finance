"""Verifier audit gate: 0 false positives and < 1% false negatives, per language."""

import json
from collections import defaultdict
from pathlib import Path

from indicfin.verifier.verify import verify

AUDIT = Path(__file__).parent / "fixtures" / "verifier_audit.jsonl"


def results():
    rows = [json.loads(x) for x in AUDIT.read_text(encoding="utf-8").split("\n") if x]
    by_lang = defaultdict(lambda: {"n": 0, "fp": [], "fn": []})
    for c in rows:
        got = verify(c["record"], c["completion"]).correct
        s = by_lang[c["record"]["language"]]
        s["n"] += 1
        if got and not c["expect_correct"]:
            s["fp"].append((c["case"], c["kind"]))
        if not got and c["expect_correct"]:
            s["fn"].append((c["case"], c["kind"]))
    return rows, dict(by_lang)


def test_audit_size_and_coverage():
    rows, by_lang = results()
    assert len(rows) >= 200 and set(by_lang) == {"en", "hi", "hinglish"}
    assert {c["kind"] for c in rows} >= {
        "devanagari_digits",
        "lakh_word",
        "two_boxes",
        "insufficient_on_answerable",
        "number_on_unanswerable",
        "rounded_within_tolerance",
        "beyond_tolerance",
    }


def test_zero_false_positives_per_language():
    _, by_lang = results()
    assert {k: v["fp"] for k, v in by_lang.items()} == {k: [] for k in by_lang}


def test_false_negatives_below_one_percent_per_language():
    _, by_lang = results()
    for lang, s in by_lang.items():
        assert len(s["fn"]) / s["n"] < 0.01, (lang, s["fn"])

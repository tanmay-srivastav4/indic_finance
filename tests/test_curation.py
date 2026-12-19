from indicfin.curation.gsm8k import _compose, convert
from indicfin.verifier.verify import verify

ROW = {
    "question": "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. "
    "How much did she earn?",
    "answer": "Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = "
    "$<<0.2*50=10>>10.\n#### 10",
}


def test_compose_substitutes_earlier_results():
    assert _compose([("12/60", "0.2"), ("0.2*50", "10")]) == "(12/60)*50"


def test_convert_produces_verified_solution():
    rec = convert(ROW, 7)
    assert rec["id"] == "gsm8k-00007" and rec["tier"] == 0 and rec["language"] == "en"
    assert "calc: (12/60)*50" in rec["solution"] and "<<" not in rec["solution"]
    assert [s["value"] for s in rec["steps"]] == ["0.2", "10"]
    v = verify(rec, rec["solution"])
    assert v.correct and v.calc_ok


def test_convert_rejects_what_the_gate_cannot_check():
    assert convert({"question": "q", "answer": "no annotations\n#### 5"}, 0) is None
    half = {
        "question": "She sold 48 clips, then half as many. Total?",
        "answer": "48/2 = <<48/2=24>>24\n48+24 = <<48+24=72>>72\n#### 72",
    }
    assert convert(half, 0) is None  # '2' is not in the question: calc anti-gaming rule rejects it

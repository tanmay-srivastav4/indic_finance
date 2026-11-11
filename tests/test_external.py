from indicfin.evaluation.external import MONEY, mcq_correct, option_value, score_mcq

BOX = chr(92) + "boxed"
ROW = {"id": "x", "language": "hi", "gold": "616", "options": ["1450", "1080", "576", "616"], "money": False}


def test_option_values():
    assert str(option_value("₹ 2,800")) == "2800" and str(option_value("30 दिन")) == "30"
    assert option_value("3:4") is None and option_value("2 and 3") is None


def test_mcq_scoring():
    assert mcq_correct(ROW, f"{BOX}{{616}}") and mcq_correct(ROW, f"{BOX}{{617}}")  # within 0.5%, nearest is gold
    assert not mcq_correct(ROW, f"{BOX}{{576}}") and not mcq_correct(ROW, "616")  # wrong option / no box
    assert not mcq_correct(ROW, f"{BOX}{{616}} {BOX}{{576}}")  # two boxes
    s = score_mcq([ROW, ROW], [f"{BOX}{{616}}", f"{BOX}{{INSUFFICIENT}}"])
    assert s["accuracy"] == 0.5 and s["hi"] == 0.5 and s["insufficient"] == 1


def test_money_filter_word_boundaries():
    assert MONEY.search("मासिक आय का 10%") and MONEY.search("cost is Rs. 50")
    assert not MONEY.search("घन और गोले के आयतन") and not MONEY.search("in 5 years")

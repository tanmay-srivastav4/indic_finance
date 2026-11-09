"""Render questions and code-written step solutions per language (spec 5.3, 5.4, 6.3)."""

import random
from decimal import Decimal

from indicfin.families import FAMILIES
from indicfin.families.base import Params, f

from . import en, hi, hinglish
from .numbers import money, pct, value

LANGS = {"en": en, "hi": hi, "hinglish": hinglish}
PERCENT_PARAMS = {"rate", "d", "d1", "d2", "r"}


def _slots(fid: str, p: Params, lang: str, rng: random.Random) -> dict[str, str]:
    L = LANGS[lang]
    out = {"item": rng.choice(L.ITEMS)}
    for k, v in p.items():
        if k in PERCENT_PARAMS:
            out[k] = pct(v, lang, rng)
        elif k == "t" or (k == "n" and fid == "ci"):
            out[k] = L.years(f(v))
        elif k == "n":
            out[k] = L.months(f(v))
        elif k == "k":
            out["freq"] = L.FREQ[int(v)]
        else:
            out[k] = money(v, lang, rng)
    return out


def unanswerable_params(fid: str, lang: str = "en") -> list[str]:
    return list(LANGS[lang].UNANSWERABLE.get(fid, {}))


def render_question(fid: str, p: Params, lang: str, rng: random.Random, missing: str | None = None) -> tuple[str, str]:
    """Returns (template_id, question). `missing` selects an unanswerable template lacking that param."""
    L = LANGS[lang]
    pool = L.UNANSWERABLE[fid][missing] if missing else L.QUESTIONS[fid]
    i = rng.randrange(len(pool))
    tid = f"{fid}.{lang}.{'u_' + missing + '.' if missing else ''}{i:02d}"
    return tid, pool[i].format(**_slots(fid, p, lang, rng))


def _pretty(expr: str) -> str:
    # our step exprs never contain negative literals, so every "-" is binary
    return expr.replace("**", "^").replace("*", " × ").replace("+", " + ").replace("-", " - ")


def render_solution(fid: str, p: Params, lang: str, missing: str | None = None) -> str:
    L = LANGS[lang]
    if missing:
        what = L.MISSING.get((fid, missing), L.MISSING[missing])
        return L.INSUFFICIENT_LINE.format(missing=what) + "\n\\boxed{INSUFFICIENT}"
    fam = FAMILIES[fid]
    lines = [
        f"{i}. {L.STEP_LABELS[s.kind]} = {_pretty(s.expr)} = {value(s.value)}" for i, s in enumerate(fam.steps(p), 1)
    ]
    answer: Decimal = fam.solve(p)
    lines += [f"calc: {fam.reference_calc(p)}", f"\\boxed{{{f(answer)}}}"]
    return "\n".join(lines)

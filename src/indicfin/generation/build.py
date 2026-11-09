"""Build all splits: template questions + code-written solutions in en/hi/hinglish (spec 6.2).

Splits are assigned per group (one problem rendered in up to 3 languages) and every (family, params)
is used at most once across all splits, so no problem can leak between train and test.

    python -m indicfin.generation.build --config configs/data.yaml --out data
"""

import argparse
import json
import logging
import random
from pathlib import Path

import yaml

from indicfin.families import FAMILIES, HELD_OUT, TRAIN
from indicfin.families.base import f
from indicfin.render import render_question, render_solution, unanswerable_params
from indicfin.verifier.verify import verify

from .schema import Record, StepRec, Target

log = logging.getLogger(__name__)
LANG_ORDER = ("en", "hi", "hinglish")


def load_config(path: str | Path = "configs/data.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _record(fid, p, lang, missing, split, gid, cfg, rng) -> dict:
    fam = FAMILIES[fid]
    tid, question = render_question(fid, p, lang, rng, missing=missing)
    shown = {k: v for k, v in p.items() if k != missing}
    if missing:
        target = Target(type="insufficient", value="INSUFFICIENT", tol_abs=str(fam.tol_abs), tol_rel=str(fam.tol_rel))
        ref, steps = None, []
    else:
        target = Target(type="currency", value=str(fam.solve(p)), tol_abs=str(fam.tol_abs), tol_rel=str(fam.tol_rel))
        ref = fam.reference_calc(p)
        steps = [StepRec(kind=s.kind, expr=s.expr, value=str(s.value)) for s in fam.steps(p)]
    rec = Record(
        id=f"{fid}-{gid:06d}-{lang}",
        group_id=f"g_{gid:06d}",
        task_family=fid,
        tier=fam.tier,
        language=lang,
        template_id=tid,
        params={k: f(v) for k, v in shown.items()},
        missing_param=missing,
        question_numbers=[f(v) for k, v in shown.items() if k != "k"],  # compounding freq is a word
        question=question,
        answerable=missing is None,
        target=target,
        reference_calc=ref,
        steps=steps,
        solution=render_solution(fid, p, lang, missing=missing),
        split=split,
        generator_version=cfg["generator_version"],
        seed=cfg["seed"],
    ).model_dump()
    v = verify(rec, rec["solution"])  # spec 6.3: every code-written solution must pass the verifier
    assert v.correct and (v.calc_ok is True if rec["answerable"] else v.calc_ok is None), (rec["id"], v)
    return rec


def build(cfg: dict) -> dict[str, list[dict]]:
    rng = random.Random(cfg["seed"])
    seen: set = set()
    gid = 0
    out: dict[str, list[dict]] = {}
    for split, s in cfg["splits"].items():
        fams = HELD_OUT if s["families"] == "heldout" else TRAIN
        rows = []
        for g in range(s["groups"]):
            fid = fams[g % len(fams)]
            while True:  # each concrete problem appears once across all splits
                p = FAMILIES[fid].sample(rng)
                key = (fid, tuple(sorted(p.items())))
                if key not in seen:
                    seen.add(key)
                    break
            u = s.get("unanswerable", 0.0)
            missing = rng.choice(unanswerable_params(fid)) if u and rng.random() < u else None
            gid += 1
            for lang in LANG_ORDER:
                if s.get("lang_mix") and rng.random() >= cfg["lang_keep"][lang]:
                    continue
                rows.append(_record(fid, p, lang, missing, split, gid, cfg, rng))
        out[split] = rows
    return out


def dumps(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(a.config)
    log.info("config: %s", cfg)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for split, rows in build(cfg).items():
        (Path(a.out) / f"{split}.jsonl").write_text(dumps(rows), encoding="utf-8")
        log.info("%s: %d rows", split, len(rows))


if __name__ == "__main__":
    main()

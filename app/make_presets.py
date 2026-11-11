"""Demo presets (spec 11): fresh questions from our generator, checked against every split so none is a train/test
item. Base-model and our-model answers are filled in later on GPU (precomputed for the side-by-side view).

    PYTHONPATH=src python app/make_presets.py
"""

import json
import random
from pathlib import Path

from indicfin.families import FAMILIES
from indicfin.generation.build import _record, load_config

PRESETS = [  # (label, family, language, missing param)
    ("Hindi EMI", "emi", "hi", None),
    ("Hinglish GST bill", "gst_add", "hinglish", None),
    ("Held-out type: discount then GST (never trained on)", "disc_then_gst", "en", None),
    ("Missing information: GST rate not given", "gst_add", "en", "rate"),
    ("Hindi compound interest", "ci", "hi", None),
]


def used_params() -> set:
    seen = set()
    for f in Path("data").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").split("\n"):
            if line and '"task_family"' in line:
                r = json.loads(line)
                if "params" in r and "task_family" in r:
                    seen.add((r["task_family"], tuple(sorted(r["params"].items()))))
    return seen


def main() -> None:
    cfg = load_config()
    seen = used_params()
    rng = random.Random("indicfin-demo-presets")
    out = []
    for label, fid, lang, missing in PRESETS:
        while True:
            p = FAMILIES[fid].sample(rng)
            rec = _record(fid, p, lang, missing, "demo", 900000 + len(out), cfg, rng)
            if (fid, tuple(sorted(rec["params"].items()))) not in seen:
                break
        out.append({"label": label, "record": rec, "base_answer": None, "our_answer": None})
    path = Path(__file__).with_name("presets.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for o in out:
        print(o["label"], "|", o["record"]["question"], "|", o["record"]["target"]["value"])


if __name__ == "__main__":
    main()

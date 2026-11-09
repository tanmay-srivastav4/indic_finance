"""Freeze the splits: write configs/FROZEN.json with per-split sha256 of the canonical JSONL (spec 6.4).

Data files are gitignored, but the build is deterministic, so tests/test_split_leakage.py rebuilds in memory and
asserts the checksums still match: any change to generator/templates/config after the freeze fails the tests.

    python -m indicfin.generation.freeze --config configs/data.yaml
"""

import argparse
import hashlib
import json
from pathlib import Path

from .build import build, dumps, load_config

FROZEN = Path("configs/FROZEN.json")


def checksums(cfg: dict) -> dict[str, str]:
    return {s: hashlib.sha256(dumps(rows).encode("utf-8")).hexdigest() for s, rows in build(cfg).items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    cfg = load_config(ap.parse_args().config)
    FROZEN.write_text(json.dumps({"generator_version": cfg["generator_version"], "sha256": checksums(cfg)}, indent=1))
    print(FROZEN.read_text())


if __name__ == "__main__":
    main()

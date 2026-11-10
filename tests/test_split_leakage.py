import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from indicfin.families import HELD_OUT
from indicfin.generation.build import build, load_config
from indicfin.generation.freeze import FROZEN, checksums

TRAIN_SIDE = ("sft", "rl_pool", "dev", "select")
TESTS = ("test_infamily", "test_heldout", "test_abstain")


@pytest.fixture(scope="module")
def data():
    return build(load_config())


def test_group_ids_disjoint(data):
    owner = {}
    for split, rows in data.items():
        for g in {r["group_id"] for r in rows}:
            assert g not in owner, (g, owner.get(g), split)
            owner[g] = split


def test_heldout_families_only_in_test_heldout(data):
    for split, rows in data.items():
        fams = {r["task_family"] for r in rows}
        if split == "test_heldout":
            assert fams == set(HELD_OUT)
        else:
            assert not fams & set(HELD_OUT), split


def _tokens(q: str) -> frozenset:
    return frozenset(re.findall(r"\w+", q.lower()))


def test_no_near_duplicates_train_vs_test(data):
    # Near-duplicate = same stated numbers AND word-Jaccard > 0.9. (Same template with different numbers is a
    # different problem, not a leak; exact (family, params) reuse is already impossible by construction.)
    by_nums = defaultdict(list)
    for s in TRAIN_SIDE:
        for r in data[s]:
            by_nums[tuple(sorted(r["question_numbers"]))].append(_tokens(r["question"]))
    for s in TESTS:
        for r in data[s]:
            t = _tokens(r["question"])
            for u in by_nums.get(tuple(sorted(r["question_numbers"])), []):
                assert len(t & u) / len(t | u) <= 0.9, (s, r["id"])


def test_split_shapes(data):
    sft = data["sft"]
    n = len(sft)
    assert 2700 <= n <= 3300
    mix = Counter(r["language"] for r in sft)
    for lang, want in {"en": 0.40, "hi": 0.35, "hinglish": 0.25}.items():
        assert abs(mix[lang] / n - want) < 0.04, mix
    unans = sum(not r["answerable"] for r in sft) / n
    assert 0.11 <= unans <= 0.19, unans
    assert Counter(r["language"] for r in data["test_infamily"]) == {"en": 150, "hi": 150, "hinglish": 150}
    assert all(r["answerable"] for r in data["test_infamily"] + data["test_heldout"])
    assert all(not r["answerable"] for r in data["test_abstain"])
    assert len(data["dev"]) == 150 and any(not r["answerable"] for r in data["dev"])


def test_frozen_checksums_unchanged():
    if not FROZEN.exists():
        pytest.skip("splits not frozen yet")
    frozen = json.loads(Path(FROZEN).read_text())["sha256"]
    now = checksums(load_config())
    # splits added after the freeze (e.g. select) are generated after the frozen ones and must not change them
    assert {k: now[k] for k in frozen} == frozen, "generator/templates/config changed after freeze"

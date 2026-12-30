import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import score_d046  # noqa: E402
from pair_gradient_share import count_pairs  # noqa: E402
from score_d048 import score, sign_flip_p  # noqa: E402


def test_sign_flip_matches_full_enumeration():
    rng = random.Random(0)
    for n in (1, 2, 7, 10):
        diffs = [rng.gauss(3, 10) for _ in range(n)]
        assert sign_flip_p(diffs) == score_d046.sign_flip_p(diffs)
    assert sign_flip_p([1.0, -1.0]) == 1.0
    assert sign_flip_p([1.0] * 32) == 2 / 2**32


def runs(gain, ds_change=0.0, malformed=0.0):
    out = {}
    for seed in range(8):
        for mode, extra, ds in (("ordinary", 0, 0), ("contrast", gain, ds_change)):
            split = {"ds": 0.8 + ds, "udr": 0.1, "war": 0.9, "malformed": malformed}
            success = 0.5 + 0.01 * seed + extra
            out[mode, seed] = {
                **dict.fromkeys(("test", "stress", "hard"), split),
                "paired_success": success,
                "cells": {"a": success},
            }
    return out


@pytest.mark.parametrize(
    "args, confirmed",
    [((0.05,), True), ((0.02,), False), ((-0.05,), False), ((0.05, -0.03), False), ((0.05, 0, 0.02), False)],
)
def test_gates(args, confirmed):
    assert score(runs(*args), list(range(8)))["confirmed"] is confirmed


def test_pair_counts_need_reward_variation_on_both_sides():
    def group(*rewards):
        return [{"total_reward": r} for r in rewards]

    ids = ["a", "a:swapped", "b", "b:swapped"] * 2
    updates = [
        group(1, 0) + group(0, 1) + group(1, 0) + group(1, 1),
        group(1, 1) + group(0, 0) + group(1, 1) + group(1, 0),
    ]
    counts = count_pairs(ids, updates, num_generations=2, phase_length=1)
    assert counts[0] == {"groups": 4, "live_groups": 3, "pairs": 2, "both_live": 1, "one_live": 1}
    assert counts[1] == {"groups": 4, "live_groups": 1, "pairs": 2, "both_live": 0, "one_live": 1}
    with pytest.raises(ValueError, match="training rows"):
        count_pairs(ids + ["c"], updates, num_generations=2)

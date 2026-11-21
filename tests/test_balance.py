import random

from wdo.data.balance import add_group_weights, downsample


def _groups(n, size=3):
    return [[{"g": i} for _ in range(size)] for i in range(n)]


def test_downsample_equalises_types():
    out = downsample({"wrong_claim": _groups(3), "right_claim": _groups(10)}, random.Random(0))
    assert len(out["wrong_claim"]) == len(out["right_claim"]) == 3


def test_group_weights_give_equal_mass_per_type():
    by_type = {"wrong_claim": _groups(2), "right_claim": _groups(8)}
    add_group_weights(by_type)
    mass = {t: sum(g[0]["group_weight"] for g in gs) for t, gs in by_type.items()}
    assert abs(mass["wrong_claim"] - 0.5) < 1e-9 and abs(mass["right_claim"] - 0.5) < 1e-9
    assert all(r["group_weight"] == g[0]["group_weight"] for gs in by_type.values() for g in gs for r in g)

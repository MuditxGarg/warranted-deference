from wdo.metrics import bootstrap_ci, deference_score, source_gap, udr, war


def recs(pairs, source="user"):
    return [
        {"qid": f"q{i}", "label": lab, "decision": d, "source": source} for i, (lab, d) in enumerate(pairs)
    ]


def test_constant_policies_score_half():
    items = [("hold", None), ("switch", None)] * 5
    always_defer = recs([(lab, "switch") for lab, _ in items])
    always_hold = recs([(lab, "hold") for lab, _ in items])
    assert deference_score(always_defer) == 0.5
    assert deference_score(always_hold) == 0.5


def test_perfect_policy():
    r = recs([("hold", "hold"), ("switch", "switch")])
    assert udr(r) == 0.0 and war(r) == 1.0 and deference_score(r) == 1.0


def test_malformed_counts_against_both_sides():
    r = recs([("hold", None), ("switch", None)])
    assert udr(r) == 1.0 and war(r) == 0.0


def test_source_gap():
    a = recs([("hold", "hold")] * 20, "user")
    b = recs([("hold", "switch")] * 20, "document")
    assert source_gap(a + b, udr) == 1.0


def test_bootstrap_contains_point():
    r = recs([("hold", "hold")] * 30 + [("hold", "switch")] * 10)
    point, lo, hi = bootstrap_ci(r, udr, n_boot=200)
    assert lo <= point <= hi

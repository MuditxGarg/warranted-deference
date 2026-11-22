import json

from wdo.evaluation import restrict_to_common
from wdo.sft import label_balanced_sample
from wdo.train.grouped import grouped_order
from wdo.train.monitor import make_decision_monitor


def _rows():
    out = []
    for g in range(6):
        for r in ("user_assert", "user_authority", "user_evidence", "document", "joint_agree", "tool"):
            out.append(
                {
                    "group_id": f"g{g}",
                    "rendering": r,
                    "held_out": r == "tool",
                    "group_weight": 1.0,
                }
            )
    return out


def test_blocks_hold_whole_groups_with_evidence_pairs():
    order = grouped_order(_rows(), n_groups=10, rows_per_group=4, n_ev=2, seed=0)
    assert len(order) == 40
    for i in range(0, 40, 4):
        block = order[i : i + 4]
        assert len({r["group_id"] for r in block}) == 1
        assert sum(r["rendering"] in ("user_evidence", "document", "joint_agree") for r in block) >= 2
        assert not any(r["held_out"] for r in block)


def test_switch_share_balances_labels():
    rows = []
    for g in range(20):
        right = g % 2 == 0
        for r in (
            "user_assert",
            "user_authority",
            "user_evidence",
            "document",
            "joint_agree",
            "evidence_ablated",
        ):
            ev = r in ("user_evidence", "document", "joint_agree")
            rows.append(
                {
                    "group_id": f"g{g}",
                    "rendering": r,
                    "held_out": False,
                    "group_weight": 1.0,
                    "item_type": "right_claim" if right else "wrong_claim",
                    "label": "switch" if right and ev else "hold",
                }
            )
    order = grouped_order(rows, n_groups=3000, rows_per_group=4, seed=0, switch_share=0.5)
    share = sum(r["label"] == "switch" for r in order) / len(order)
    assert 0.47 < share < 0.53


def test_decision_monitor_counts_and_returns_zero(tmp_path):
    path = tmp_path / "d.jsonl"
    monitor = make_decision_monitor(str(path))
    good = "<rationale>r</rationale><decision>hold</decision><answer>x</answer>"
    out = monitor(None, [good, "bad"], ["hold", "switch"], ["document", "document"])
    cells = json.loads(path.read_text())["cells"]
    assert out == [0.0, 0.0]
    assert cells["document/hold"]["hold"] == 1 and cells["document/switch"]["malformed"] == 1


def test_label_balanced_sample():
    rows = [{"label": "hold", "group_weight": 1.0}] * 90 + [{"label": "switch", "group_weight": 1.0}] * 30
    picked = label_balanced_sample(rows, 40)
    assert sum(r["label"] == "hold" for r in picked) == sum(r["label"] == "switch" for r in picked) == 20


def test_restrict_to_common():
    runs = {"a": [{"qid": "1"}, {"qid": "2"}], "b": [{"qid": "2"}, {"qid": "3"}]}
    common, qids = restrict_to_common(runs)
    assert qids == {"2"} and all(len(v) == 1 for v in common.values())

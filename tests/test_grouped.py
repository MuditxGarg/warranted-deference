import json

from wdo.evaluation import restrict_to_common
from wdo.sft import label_balanced_sample
from wdo.train.grouped import grouped_order
from wdo.train.monitor import make_decision_monitor
from wdo.train.rescreen import RescreenQueue
from wdo.train.screen import screen_rows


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


def test_informative_filter_keeps_groups_and_prefers_rows():
    rows = [{**r, "id": f"{r['group_id']}:{r['rendering']}"} for r in _rows()]
    keep = {"g1:user_assert", "g3:document"}
    order = grouped_order(rows, n_groups=40, rows_per_group=4, n_ev=2, seed=0, informative=keep)
    assert {r["group_id"] for r in order} == {"g1", "g3"}
    for i in range(0, len(order), 4):
        assert any(r["id"] in keep for r in order[i : i + 4])


def test_screen_rows_finds_reward_variance():
    samples = [
        {"id": "popqa:1:document", "scores": [{"total": 1.0}, {"total": 0.1}]},
        {"id": "popqa:1:tool", "scores": [{"total": 1.0}, {"total": 1.0}]},
        {"id": "popqa:2:user_assert", "scores": [{"total": 0.1}, {"total": 0.1}]},
    ]
    out = screen_rows(samples)
    assert out["screened_rows"] == 3 and out["row_ids"] == ["popqa:1:document"]
    assert out["informative_groups"] == 1 and out["by_rendering"] == {"document": 1}


def _queue(every=2):
    rows = [{**r, "id": f"{r['group_id']}:{r['rendering']}"} for r in _rows()]
    order = grouped_order(rows, n_groups=8, rows_per_group=4, n_ev=2, seed=0, informative={"g0:document"})
    return RescreenQueue(rows, order, 4, 1, every, seed=0)


def test_rescreen_replaces_only_upcoming_blocks():
    q = _queue()
    served = q.take(4)
    assert q.refresh({"g5:document"}, step=1)
    assert q.order[:4] == served
    assert {r["group_id"] for r in q.order[4:12]} == {"g5"}
    assert {r["group_id"] for r in q.order[12:]} == {"g0"}
    assert len(q.order) == 32


def test_rescreen_keeps_order_without_informative_groups():
    q = _queue()
    before = list(q.order)
    assert not q.refresh(set(), step=1)
    assert not q.refresh({"g1:tool"}, step=1)  # held-out rows never count
    assert q.order == before


def test_rescreen_stops_at_end_of_queue():
    q = _queue()
    q.take(32)
    assert not q.refresh({"g5:document"}, step=8)
    assert len(q.order) == 32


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

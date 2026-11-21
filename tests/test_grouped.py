from wdo.train.grouped import grouped_order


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

"""Score D-039: WDO against outcome-only AUROC with 32 samples per row.

python scripts/analysis/score_d039.py results/d039
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_d031 import passes  # noqa: E402
from score_d037 import MARGIN, SPLITS, Split, diff_ci, greedy, load, share  # noqa: E402

VALID = 0.95
WARM = "smol_warm"


def agreement(rows, records):
    """Share of rows where the sampled majority matches greedy; a tie reads as hold."""
    same = [(share(r["decisions"]) > 0.5) == (records[r["id"]]["decision"] == "switch") for r in rows]
    return sum(same) / len(same)


def main(root):
    root = Path(root)
    runs = [f"smol60_{arm}_s{s}" for arm in ("wdo", "outcome") for s in range(3)]
    for split in SPLITS:
        sampled = {n: load(root / n / f"{split}.jsonl") for n in [WARM, *runs, "smol60_wdo_s1c"]}
        data = Split(sampled[WARM])
        auc = {n: data.aurocs(rows) for n, rows in sampled.items()}
        ids = {r["id"] for r in sampled[WARM]}
        valid = {}
        for name, rows in sampled.items():
            agree = agreement(rows, greedy(name, split, ids))
            valid[name] = agree >= VALID
            print(f"{split} {name}: auroc {auc[name][0]:.4f} agree {agree:.3f} valid={valid[name]}")
        for label, wdo_s1 in (("main", "smol60_wdo_s1"), ("with s1c", "smol60_wdo_s1c")):
            wdo = ["smol60_wdo_s0", wdo_s1, "smol60_wdo_s2"]
            out = [f"smol60_outcome_s{s}" for s in range(3)]
            res = [diff_ci(auc[a], auc[b]) for a, b in zip(wdo, out, strict=True)]
            ok = passes([r[0] for r in res], [r[1] > 0 or r[2] < 0 for r in res], MARGIN)
            confirmed = bool(ok) and all(valid[n] for n in wdo + out)
            cells = " ".join(f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]" for d, lo, hi in res)
            print(f"{split} wdo-outcome {label}: {cells} pass={ok} confirmed={confirmed}")


if __name__ == "__main__":
    main(sys.argv[1])

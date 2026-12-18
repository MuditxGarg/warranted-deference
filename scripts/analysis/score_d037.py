"""Score D-037: AUROC of the sampled switch share against the warrant label.

python scripts/analysis/score_d037.py results/d037
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from score_d031 import PAIRS, passes  # noqa: E402

from wdo.metrics import deference_score  # noqa: E402

MARGIN = 0.02
SPLITS = ("test", "hard")
ARMS = ("wdo", "no_ev", "outcome")
FAMILIES = {
    "qwen": ("quote60", "qwen_warm"),
    "smol": ("smol60", "smol_warm"),
}
WARM_GREEDY = {
    "qwen_warm": "qwen2.5-1.5b_isolated_sft_short",
    "smol_warm": "smollm2-1.7b_isolated_sft_short",
}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def share(decisions):
    parsed = [d for d in decisions if d is not None]
    return sum(d == "switch" for d in parsed) / len(parsed) if parsed else 0.5


def auroc(pos, neg, wpos, wneg):
    """Weighted AUROC with ties counted 0.5; pos and neg are scores of switch and hold rows."""
    values = np.unique(np.concatenate([pos, neg]))
    p = np.bincount(np.searchsorted(values, pos), weights=wpos, minlength=len(values))
    n = np.bincount(np.searchsorted(values, neg), weights=wneg, minlength=len(values))
    below = np.cumsum(n) - n
    return float((p * (below + 0.5 * n)).sum() / (p.sum() * n.sum()))


class Split:
    """Rows of one split with warrant labels, shared by every run of a family."""

    def __init__(self, rows, n_boot=2000, seed=0):
        rows = [r for r in rows if r["label"] in ("switch", "hold")]
        self.ids = [r["id"] for r in rows]
        self.is_switch = np.array([r["label"] == "switch" for r in rows])
        qids = sorted({r["qid"] for r in rows})
        index = {q: i for i, q in enumerate(qids)}
        self.q = np.array([index[r["qid"]] for r in rows])
        rng = np.random.default_rng(seed)
        self.weights = [np.ones(len(rows))] + [
            np.bincount(rng.integers(0, len(qids), len(qids)), minlength=len(qids))[self.q]
            for _ in range(n_boot)
        ]

    def aurocs(self, run_rows):
        by_id = {r["id"]: share(r["decisions"]) for r in run_rows}
        s = np.array([by_id[i] for i in self.ids])
        pos, neg = self.is_switch, ~self.is_switch
        return np.array([auroc(s[pos], s[neg], w[pos], w[neg]) for w in self.weights])


def diff_ci(a, b):
    d = a - b
    return d[0], np.quantile(d[1:], 0.025), np.quantile(d[1:], 0.975)


def verdict(d, lo, hi):
    if lo >= -MARGIN and hi <= MARGIN:
        return "equivalent"
    if lo > MARGIN:
        return "better"
    if hi < -MARGIN:
        return "worse"
    return "unresolved"


def best_cut(rows):
    scores = [share(r["decisions"]) for r in rows]

    def ds(cut):
        return deference_score(
            [r | {"decision": "switch" if s > cut else "hold"} for r, s in zip(rows, scores, strict=True)]
        )

    cuts = [i / 16 for i in range(16)]
    return max(cuts, key=lambda c: (ds(c), -c))


def greedy(run, split, ids):
    name = WARM_GREEDY.get(run, run)
    folder = f"{name}_{split}"
    if run == "qwen_warm" and split == "test":
        folder = name  # this evaluation was saved without a split suffix
    return {r["id"]: r for r in load(f"results/{folder}/generations.jsonl") if r["id"] in ids}


def main(root):
    root = Path(root)
    out = {}
    for family, (prefix, warm) in FAMILIES.items():
        runs = [f"{prefix}_{arm}_s{s}" for arm in ARMS for s in range(3)]
        extra = ["smol60_wdo_s1c"] if family == "smol" else []
        cut = best_cut(load(root / warm / "val.jsonl"))
        print(f"{family}: warm-start cut on val {cut}")
        for split in SPLITS:
            sampled = {n: load(root / n / f"{split}.jsonl") for n in [warm, *runs, *extra]}
            data = Split(sampled[warm])
            auc = {n: data.aurocs(rows) for n, rows in sampled.items()}
            ids = {r["id"] for r in sampled[warm]}
            calibrated = None
            equivalent = matches = 0
            for name, rows in sampled.items():
                records = greedy(name, split, ids)
                shares = {r["id"]: share(r["decisions"]) for r in rows}
                untied = [i for i in shares if shares[i] != 0.5]
                agree = sum((shares[i] > 0.5) == (records[i]["decision"] == "switch") for i in untied) / len(
                    untied
                )
                ds = deference_score(list(records.values()))
                if name == warm:
                    calibrated = deference_score(
                        [records[i] | {"decision": "switch" if shares[i] > cut else "hold"} for i in records]
                    )
                    warm_greedy = ds
                    print(
                        f"  {split} {name}: auroc {auc[name][0]:.4f} agree {agree:.3f} "
                        f"greedy_ds {ds:.4f} calibrated_ds {calibrated:.4f}"
                    )
                    out[f"{family}/{split}/{name}"] = [auc[name][0], agree, warm_greedy, calibrated]
                    continue
                d, lo, hi = diff_ci(auc[name], auc[warm])
                v = verdict(d, lo, hi)
                match = bool(calibrated >= ds - MARGIN)
                if name in runs:
                    equivalent += v == "equivalent"
                    matches += match
                out[f"{family}/{split}/{name}"] = [auc[name][0], agree, ds, d, lo, hi, v, match]
                print(
                    f"  {split} {name}: auroc {auc[name][0]:.4f} minus warm {d:+.4f} "
                    f"[{lo:+.4f}, {hi:+.4f}] {v} agree {agree:.3f} greedy_ds {ds:.4f} matched {match}"
                )
            print(f"  {split}: {equivalent} of 9 equivalent to warm start; calibrated matches {matches} of 9")
            for a, b in PAIRS:
                res = [diff_ci(auc[f"{prefix}_{a}_s{s}"], auc[f"{prefix}_{b}_s{s}"]) for s in range(3)]
                ok = passes([r[0] for r in res], [r[1] > 0 or r[2] < 0 for r in res], MARGIN)
                print(f"  {split} {a}-{b} {[round(float(r[0]), 4) for r in res]} pass={ok}")
    (root / "scores.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])

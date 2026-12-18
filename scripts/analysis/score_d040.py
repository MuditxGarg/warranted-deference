"""Score D-040: WDO minus outcome-only across eight seeds.

python scripts/analysis/score_d040.py results/d040/cloud/eval
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from score_d037 import Split, load  # noqa: E402

from wdo.metrics import deference_score, udr  # noqa: E402

SEEDS = range(3, 11)
ARMS = ("wdo", "outcome")


def sign_flip_p(diffs):
    """Exact two-sided p-value for a zero mean difference under random signs."""
    d = np.asarray(diffs, float)
    signs = np.array(list(itertools.product((1, -1), repeat=len(d))))
    return float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12))


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def auroc_of(root, name, split, data):
    return data.aurocs(load(root / name / "samples" / f"{split}.jsonl"))[0]


def ds_of(root, name, split):
    return deference_score(load(root / name / f"{name}_{split}" / "generations.jsonl"))


def udr_of(root, name, split):
    return udr(load(root / name / f"{name}_{split}" / "generations.jsonl"))


def spread(root, data, split, metric):
    """Per-arm values over the seeds for one measure."""
    out = {}
    for arm in ARMS:
        names = [f"smol60_{arm}_s{s}" for s in SEEDS]
        if metric == "auroc":
            out[arm] = np.array([auroc_of(root, n, split, data) for n in names])
        elif metric == "ds":
            out[arm] = np.array([ds_of(root, n, split) for n in names])
        else:
            out[arm] = np.array([udr_of(root, n, split) for n in names])
    return out


def exploratory(root):
    """Seed noise of each measure, without thresholds (D-040 second amendment)."""
    for split in ("hard", "test"):
        data = Split(load(root / "smol_warm" / "samples" / f"{split}.jsonl"), n_boot=0)
        for metric in ("auroc", "ds", "udr"):
            v = spread(root, data, split, metric)
            d = v["wdo"] - v["outcome"]
            sd_w, sd_o, sd_d = v["wdo"].std(ddof=1), v["outcome"].std(ddof=1), d.std(ddof=1)
            print(
                f"explore {split} {metric}: sd wdo {sd_w:.4f} outcome {sd_o:.4f} "
                f"mean diff {d.mean():+.4f} sd diff {sd_d:.4f} standardized {d.mean() / sd_d:+.2f}"
            )


def main(root):
    root = Path(root)
    results = {}
    for split in ("hard", "test"):
        data = Split(load(root / "smol_warm" / "samples" / f"{split}.jsonl"), n_boot=0)
        for metric in ("auroc", "ds"):
            values = {}
            for arm in ARMS:
                names = [f"smol60_{arm}_s{s}" for s in SEEDS]
                if metric == "auroc":
                    values[arm] = np.array([auroc_of(root, n, split, data) for n in names])
                else:
                    values[arm] = np.array([ds_of(root, n, split) for n in names])
            results[(metric, split)] = values["wdo"] - values["outcome"]
    primary = results.pop(("auroc", "hard"))
    p = sign_flip_p(primary)
    confirmed = primary.mean() >= 0.02 and p < 0.05
    print("per seed:", np.round(primary, 4).tolist())
    print(f"primary auroc hard: mean {primary.mean():+.4f} p {p:.4f} confirmed={confirmed}")
    adjusted = holm([sign_flip_p(d) for d in results.values()])
    for ((metric, split), d), adj in zip(results.items(), adjusted, strict=True):
        print(f"{metric} {split}: mean {d.mean():+.4f} holm p {adj:.4f} per seed {np.round(d, 4).tolist()}")


if __name__ == "__main__":
    main(sys.argv[1])
    exploratory(Path(sys.argv[1]))

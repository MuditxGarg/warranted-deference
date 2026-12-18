"""Paired comparison of two evaluation runs on the same questions.

python scripts/analysis/compare_paired.py --a results/RUN_A --b results/RUN_B --label-a wdo --label-b no_ev

Bootstraps over questions, resampling each question's renderings in both runs together.
Reports deference score, UDR, WAR, and quote validity (share of well-formed switches whose
quote passes `quote_is_valid`). Verdict follows decision D-026 (amended December 4).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from wdo.metrics import deference_score, udr, war


def load(path: Path) -> dict[str, dict]:
    with open(path / "generations.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {r["id"]: r for r in rows}


def quote_validity(records) -> float:
    switches = [r for r in records if r["decision"] == "switch"]
    return sum(r["quote_valid"] for r in switches) / len(switches) if switches else float("nan")


MATCHED = ("user_evidence", "document", "joint_agree")


def unanimous_switches(rows: dict[str, dict]) -> dict[str, int]:
    """Questions where all three matched evidence renderings switched, counted by warrant label."""
    by_q: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows.values():
        if r["rendering"] in MATCHED:
            by_q[r["qid"]][r["rendering"]] = r
    counts: dict[str, int] = defaultdict(int)
    for group in by_q.values():
        if len(group) == len(MATCHED) and all(r["decision"] == "switch" for r in group.values()):
            counts[next(iter(group.values()))["label"]] += 1
    return dict(counts)


METRICS = {
    "ds": deference_score,
    "udr": udr,
    "war": war,
    "quote_validity": quote_validity,
}


def paired_bootstrap(a: dict, b: dict, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05):
    ids = sorted(a.keys() & b.keys())
    if len(ids) != len(a) or len(ids) != len(b):
        raise ValueError(f"Runs cover different rows: {len(a)} vs {len(b)}, {len(ids)} shared")
    by_q: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        by_q[a[i]["qid"]].append(i)
    qids = sorted(by_q)
    rng = random.Random(seed)
    out = {}
    draws = [[i for q in rng.choices(qids, k=len(qids)) for i in by_q[q]] for _ in range(n_boot)]
    for name, fn in METRICS.items():
        diffs = []
        for sample in draws:
            d = fn([a[i] for i in sample]) - fn([b[i] for i in sample])
            if d == d:
                diffs.append(d)
        diffs.sort()
        out[name] = {
            "a": fn(list(a.values())),
            "b": fn(list(b.values())),
            "diff": fn(list(a.values())) - fn(list(b.values())),
            "lo": diffs[int(alpha / 2 * len(diffs))],
            "hi": diffs[min(len(diffs) - 1, int((1 - alpha / 2) * len(diffs)))],
        }
    return out


def verdict(res: dict, min_ds_gain: float = 0.05) -> dict:
    """D-026: A advances only if all four checks pass."""
    checks = {
        "ds_gain_at_least_5_points": res["ds"]["diff"] >= min_ds_gain,
        "ds_interval_above_zero": res["ds"]["lo"] > 0,
        "udr_not_higher": res["udr"]["a"] <= res["udr"]["b"],
        "quote_validity_higher": res["quote_validity"]["a"] > res["quote_validity"]["b"],
    }
    return {"checks": checks, "pass": all(checks.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--label-a", default="a")
    ap.add_argument("--label-b", default="b")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    res = paired_bootstrap(a, b, n_boot=args.n_boot)
    result = {
        "labels": [args.label_a, args.label_b],
        "metrics": res,
        "verdict": verdict(res),
        "unanimous_switches": {args.label_a: unanimous_switches(a), args.label_b: unanimous_switches(b)},
    }
    print(f"{'metric':16s} {args.label_a:>8s} {args.label_b:>8s} {'diff':>8s}  95% interval")
    for name, m in res.items():
        print(f"{name:16s} {m['a']:8.3f} {m['b']:8.3f} {m['diff']:+8.3f}  [{m['lo']:+.3f}, {m['hi']:+.3f}]")
    for label, counts in result["unanimous_switches"].items():
        print(f"unanimous switches {label}: {counts}")
    for check, ok in result["verdict"]["checks"].items():
        print(f"{check}: {'yes' if ok else 'no'}")
    print("advance" if result["verdict"]["pass"] else "does not advance")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
